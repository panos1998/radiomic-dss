"""Voxel-based PyRadiomics preprocessing for selected axial PNG slices."""

import numpy as np
from radiomics import featureextractor
import SimpleITK as sitk

IMAGE_SIZE = (224, 224)

# Feature order from the checkpoint's precompute_npz.py.
FEATURE_FAMILIES = {'glcm': ['Autocorrelation',
          'ClusterProminence',
          'ClusterShade',
          'ClusterTendency',
          'Contrast',
          'Correlation',
          'DifferenceAverage',
          'DifferenceEntropy',
          'DifferenceVariance',
          'Id',
          'Idm',
          'Idmn',
          'Idn',
          'Imc1',
          'Imc2',
          'InverseVariance',
          'JointAverage',
          'JointEnergy',
          'JointEntropy',
          'MCC',
          'MaximumProbability',
          'SumAverage',
          'SumEntropy',
          'SumSquares'],
 'gldm': ['DependenceEntropy',
          'DependenceNonUniformity',
          'DependenceNonUniformityNormalized',
          'DependenceVariance',
          'GrayLevelNonUniformity',
          'GrayLevelVariance',
          'HighGrayLevelEmphasis',
          'LargeDependenceEmphasis',
          'LargeDependenceHighGrayLevelEmphasis',
          'LargeDependenceLowGrayLevelEmphasis',
          'LowGrayLevelEmphasis',
          'SmallDependenceEmphasis',
          'SmallDependenceHighGrayLevelEmphasis',
          'SmallDependenceLowGrayLevelEmphasis'],
 'glrlm': ['GrayLevelNonUniformity',
           'GrayLevelNonUniformityNormalized',
           'GrayLevelVariance',
           'HighGrayLevelRunEmphasis',
           'LongRunEmphasis',
           'LongRunHighGrayLevelEmphasis',
           'LongRunLowGrayLevelEmphasis',
           'LowGrayLevelRunEmphasis',
           'RunEntropy',
           'RunLengthNonUniformity',
           'RunLengthNonUniformityNormalized',
           'RunPercentage',
           'RunVariance',
           'ShortRunEmphasis',
           'ShortRunHighGrayLevelEmphasis',
           'ShortRunLowGrayLevelEmphasis'],
 'glszm': ['GrayLevelNonUniformity',
           'GrayLevelNonUniformityNormalized',
           'GrayLevelVariance',
           'HighGrayLevelZoneEmphasis',
           'LargeAreaEmphasis',
           'LargeAreaHighGrayLevelEmphasis',
           'LargeAreaLowGrayLevelEmphasis',
           'LowGrayLevelZoneEmphasis',
           'SizeZoneNonUniformity',
           'SizeZoneNonUniformityNormalized',
           'SmallAreaEmphasis',
           'SmallAreaHighGrayLevelEmphasis',
           'SmallAreaLowGrayLevelEmphasis',
           'ZoneEntropy',
           'ZonePercentage',
           'ZoneVariance'],
 'ngtdm': ['Busyness', 'Coarseness', 'Complexity', 'Contrast', 'Strength'],
 'firstorder': ['10Percentile',
                '90Percentile',
                'Energy',
                'Entropy',
                'InterquartileRange',
                'Kurtosis',
                'Maximum',
                'MeanAbsoluteDeviation',
                'Mean',
                'Median',
                'Minimum',
                'Range',
                'RobustMeanAbsoluteDeviation',
                'RootMeanSquared',
                'Skewness',
                'TotalEnergy',
                'Uniformity',
                'Variance']}

FEATURE_KEYS = [
    f"original_{family}_{feature}"
    for family, features in FEATURE_FAMILIES.items()
    for feature in features
]


def normalize_map(values):
    values = np.nan_to_num(values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    nonzero = values[values != 0]
    if nonzero.size:
        low, high = np.percentile(nonzero, [1, 99])
        if high > low:
            return ((np.clip(values, low, high) - low) / (high - low) * 255).astype(np.uint8)
    return np.zeros(values.shape, dtype=np.uint8)


def extract_stack(pixels):
    # The reference used pynrrd's default (Fortran) axis order.
    # Pad the full mask with background so PyRadiomics can recognize label 1.
    # The bundled PyRadiomics voxel kernels expect a 3D coordinate layout.
    image = sitk.GetImageFromArray(np.pad(pixels.T, 1, mode="edge")[None, ...])
    mask = sitk.GetImageFromArray(np.pad(np.ones_like(pixels, dtype=np.uint8), 1)[None, ...])
    extractor = featureextractor.RadiomicsFeatureExtractor(
        binWidth=25, kernelRadius=1, maskedKernel=True,
        force2D=True, force2Ddimension=0, voxelBatch=5000,
    )
    extractor.disableAllFeatures()
    extractor.enableFeaturesByName(**FEATURE_FAMILIES)
    maps = extractor.execute(image, mask, voxelBased=True)

    roi_size = (*IMAGE_SIZE, 1)
    reference = sitk.RegionOfInterest(image, roi_size, (1, 1, 0))
    stack = np.empty((*IMAGE_SIZE, len(FEATURE_KEYS)), dtype=np.uint8)
    for channel, key in enumerate(FEATURE_KEYS):
        feature_map = maps[key]
        start = feature_map.TransformPhysicalPointToIndex(reference.GetOrigin())
        cropped_map = sitk.RegionOfInterest(feature_map, roi_size, start)
        stack[..., channel] = normalize_map(sitk.GetArrayFromImage(cropped_map)[0])
    return stack.tobytes()


def extract_pixels(pixels):
    return extract_stack(np.frombuffer(pixels, dtype=np.uint8).reshape(IMAGE_SIZE))
