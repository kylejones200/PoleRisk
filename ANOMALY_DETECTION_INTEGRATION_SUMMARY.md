# Anomaly Detection Toolkit Integration Summary

Successfully integrated the [anomaly-detection-toolkit](https://github.com/kylejones200/anomaly-detection-toolkit) library into the polerisk codebase.

## Changes Made

### 1. **Dependencies Added**
- Added `anomaly-detection-toolkit>=1.0.0` to `requirements.txt`
- Added to `setup.py` dependencies
- Added to `pyproject.toml` dependencies

### 2. **New Integration Module**
Created `polerisk/pole_health/anomaly_detection_integration.py` with:

- **AnomalyDetector**: Single-method anomaly detector wrapper
- **EnsembleAnomalyDetector**: Multi-method ensemble detector
- **AnomalyDetectionMethod**: Enum of available methods
- **AnomalyDetectionResult**: Dataclass for detection results
- **EnsembleAnomalyResult**: Dataclass for ensemble results

### 3. **Integration with Existing Code**
- Integrated into `SoilConditionAnalyzer.analyze_temporal_trends()`
- Works alongside existing `ts2net` network analysis
- Automatically enabled when `use_network_analysis=True`
- Exported from `polerisk.pole_health.__init__.py`

### 4. **Available Detection Methods**

#### Statistical Methods
- `ZSCORE`: Z-score based detection
- `IQR`: Interquartile Range based detection
- `SEASONAL_BASELINE`: Seasonal pattern-aware detection

#### Machine Learning Methods
- `ISOLATION_FOREST`: Isolation Forest algorithm
- `LOF`: Local Outlier Factor
- `ROBUST_COVARIANCE`: Robust Covariance (Elliptic Envelope)

#### Time Series Methods
- `WAVELET`: Wavelet-based detection (excellent for noisy time series)
- `LSTM`: LSTM autoencoder (requires `[deep]` extra)
- `PYTORCH_AUTOENCODER`: PyTorch autoencoder (requires `[deep]` extra)

#### Ensemble Methods
- `ENSEMBLE`: Voting ensemble combining multiple methods

### 5. **Documentation**
- Created `docs/anomaly_detection_integration.md` with full documentation
- Created `examples/anomaly_detection_example.py` with working examples
- Updated `README.md` with anomaly detection capabilities

## Usage Examples

### Basic Usage

```python
from polerisk.pole_health.anomaly_detection_integration import (
    AnomalyDetector,
    AnomalyDetectionMethod
)

# Single method detection
detector = AnomalyDetector(
    method=AnomalyDetectionMethod.ISOLATION_FOREST,
    method_params={"contamination": 0.05}
)

result = detector.detect_time_series_anomalies(
    time_series=moisture_values,
    timestamps=dates,
    pole_id="P001"
)

print(f"Detected {result.n_anomalies} anomalies")
```

### Ensemble Detection (Recommended)

```python
from polerisk.pole_health.anomaly_detection_integration import EnsembleAnomalyDetector

ensemble = EnsembleAnomalyDetector(
    methods=[
        AnomalyDetectionMethod.ISOLATION_FOREST,
        AnomalyDetectionMethod.LOF,
        AnomalyDetectionMethod.WAVELET,
    ]
)

result = ensemble.detect_ensemble(
    time_series=moisture_values,
    timestamps=dates,
    pole_id="P001",
    consensus_threshold=0.5
)
```

### Integrated with Pole Health Assessment

```python
from polerisk.pole_health.assessment import SoilConditionAnalyzer

analyzer = SoilConditionAnalyzer()
trends = analyzer.analyze_temporal_trends(
    samples=soil_samples,
    use_network_analysis=True  # Enables anomaly detection automatically
)

# Results include anomaly detection metrics
if 'anomaly_detected' in trends:
    print(f"Anomalies: {trends['anomaly_detection_n_anomalies']}")
    print(f"Anomaly rate: {trends['anomaly_detection_rate']:.2f}%")
```

## Benefits

1. **Comprehensive Detection**: Multiple methods for different data characteristics
2. **Robust Results**: Ensemble methods combine multiple detectors
3. **Easy Integration**: Works seamlessly with existing pole health assessment
4. **Performance**: Optimized implementations for time series and multivariate data
5. **Flexibility**: Can use individual methods or ensemble approaches

## Files Modified

- `requirements.txt`: Added dependency
- `setup.py`: Added dependency
- `pyproject.toml`: Added dependency
- `polerisk/pole_health/anomaly_detection_integration.py`: New integration module
- `polerisk/pole_health/assessment.py`: Integrated anomaly detection
- `polerisk/pole_health/__init__.py`: Exported new classes
- `README.md`: Updated documentation
- `docs/anomaly_detection_integration.md`: New documentation
- `examples/anomaly_detection_example.py`: New example script

## Next Steps

1. Install the package: `pip install anomaly-detection-toolkit`
2. Test with your data using the examples
3. For deep learning: `pip install anomaly-detection-toolkit[deep]`
4. Adjust detection parameters based on your data characteristics

## References

- [anomaly-detection-toolkit GitHub](https://github.com/kylejones200/anomaly-detection-toolkit)
- [PyPI Package](https://pypi.org/project/anomaly-detection-toolkit/)
- Integration docs: `docs/anomaly_detection_integration.md`
- Examples: `examples/anomaly_detection_example.py`


