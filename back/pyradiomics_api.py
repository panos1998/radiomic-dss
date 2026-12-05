import asyncio
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from multiprocessing import get_context
import os
import subprocess
from fastapi import Body, FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field

@asynccontextmanager
async def lifespan(app: FastAPI):
    workers = max(1, int(os.getenv("PYRADIO_STACKED_WORKERS", "2")))
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        app.state.stacked_pool = pool
        yield


app = FastAPI(title="PyRadiomics API", lifespan=lifespan)

class PyRadiomicsRequest(BaseModel):
    image_path: str = Field(..., description="Path to image file inside container, e.g. /images/1.nrrd")
    mask_path: str = Field(..., description="Path to mask file inside container, e.g. /images/1_mask.nrrd")
    output_csv: str = Field(..., description="Output CSV file path, e.g. /images/results.csv")
    output_dir: str = Field(..., description="Output directory for voxel mode, e.g. /images/voxel_out")
    params_path: str = Field("/images/params.yaml", description="Path to params.yaml")
    mode: str = Field("voxel", description="Radiomics mode")
    jobs: int = Field(1, description="Parallel jobs")
    verbosity: int = Field(5, description="Verbosity level")
    format: str = Field("csv", description="Output format")

class PyRadiomicsResponse(BaseModel):
    returncode: int
    stdout: str
    stderr: str

@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}

@app.post("/run", response_model=PyRadiomicsResponse)
async def run_pyradiomics(payload: PyRadiomicsRequest) -> PyRadiomicsResponse:
    cmd = [
        "pyradiomics",
        "--verbosity",
        str(payload.verbosity),
        payload.image_path,
        payload.mask_path,
        "--mode",
        payload.mode,
        f"--jobs={payload.jobs}",
        "-o",
        payload.output_csv,
        "-f",
        payload.format,
        "--out-dir",
        payload.output_dir,
        "-p",
        payload.params_path,
    ]

    try:
        print("receiving payload", payload)
        print("receiving command", cmd)
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            cwd=os.getcwd(),
        )
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="pyradiomics CLI not found in container")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to run pyradiomics: {exc}")

    if result.returncode != 0:
        raise HTTPException(
            status_code=500,
            detail={
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            },
        )

    return PyRadiomicsResponse(
        returncode=result.returncode,
        stdout=result.stdout,
        stderr=result.stderr,
    )


@app.post("/stacked-maps", response_class=Response)
async def stacked_maps(
    request: Request,
    pixels: bytes = Body(..., media_type="application/octet-stream"),
) -> Response:
    from stacked_maps import IMAGE_SIZE, extract_pixels

    if len(pixels) != IMAGE_SIZE[0] * IMAGE_SIZE[1]:
        raise HTTPException(422, "Expected a 224 × 224 grayscale slice.")
    stack = await asyncio.get_running_loop().run_in_executor(
        request.app.state.stacked_pool, extract_pixels, pixels
    )
    return Response(stack, media_type="application/octet-stream")
