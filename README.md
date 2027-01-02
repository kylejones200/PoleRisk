# polerisk

Predictive utility pole failure analysis and maintenance optimization platform

## What You Get

`polerisk` provides comprehensive tools for analyzing utility pole health, predicting failures, and optimizing maintenance schedules. Built for utility companies, infrastructure managers, and risk analysts who need data-driven insights for pole management.

### Key Capabilities

Risk Assessment
- Analyze pole condition and failure probability
- Multi-factor risk scoring (age, material, weather exposure, load)
- Historical failure pattern analysis
- Predictive maintenance scheduling

Data-Driven Insights
- Statistical analysis of pole populations
- Geospatial visualization of risk hotspots
- Time series analysis for degradation patterns
- Cost-benefit analysis for maintenance prioritization

Machine Learning Models
- Failure prediction models
- **Comprehensive anomaly detection** using [anomaly-detection-toolkit](https://github.com/kylejones200/anomaly-detection-toolkit)
  - Statistical methods (Z-score, IQR, seasonal baseline)
  - ML methods (Isolation Forest, LOF, Robust Covariance)
  - Wavelet-based time series analysis
  - Deep learning methods (LSTM, PyTorch autoencoders)
  - Ensemble detection for robust results
- Risk clustering and pattern recognition
- Custom model training on your data

Reporting & Visualization
- Interactive dashboards
- Exportable reports (PDF, CSV, HTML)
- Map-based visualizations
- Custom analytics for your KPIs

## Installation

```bash
uv pip install polerisk
```

Or if you're using uv for project management:

```bash
uv sync
```

The package includes the following dependencies:
- **ts2net**: Time series to network conversion for pattern analysis
- **anomaly-detection-toolkit**: Comprehensive anomaly detection methods

### Optional Packages

Install additional capabilities based on your needs:

```bash
# For enhanced performance (Numba JIT compilation)
uv pip install polerisk[performance]

# For machine learning features (TensorFlow, PyTorch)
uv pip install polerisk[ml]

# For deep learning anomaly detection
uv pip install anomaly-detection-toolkit[deep]

# For web dashboard
uv pip install polerisk[web]

# For cloud deployment
uv pip install polerisk[cloud]

# Install everything
uv pip install polerisk[all]
```

Or with uv project management:

```bash
# Install with optional dependencies
uv sync --extra performance
uv sync --extra ml
uv sync --extra web
uv sync --extra cloud
uv sync --extra all
```

## Quick Start

```python
from datetime import datetime

from polerisk import (
    MaintenanceScheduler,
    PoleHealthAssessment,
    PoleInfo,
    PoleRiskScorer,
    SoilSample,
)

pole = PoleInfo(
    pole_id="P-001",
    latitude=29.76,
    longitude=-95.37,
    pole_type="wood",
    material="Southern Pine",
    height_ft=45,
    install_date=datetime(1985, 6, 1),
    voltage_class="distribution",
    structure_type="tangent",
)
samples = [
    SoilSample(
        pole_id="P-001",
        sample_date=datetime(2025, 3, 1),
        depth_inches=12,
        moisture_content=0.38,
        ph=5.1,
        bearing_capacity=110,
    )
]

# Health scores run 0-100 (higher is better); risk scores run 0-1 (higher is worse)
metrics = PoleHealthAssessment().assess_pole_health(pole, samples)
risk = PoleRiskScorer().calculate_comprehensive_risk_score(pole, metrics)
print(metrics.overall_health_score, metrics.maintenance_priority)
print(risk["composite_risk"])

# Schedule work across a fleet; the schedule is a Polars DataFrame
scheduler = MaintenanceScheduler()
schedule = scheduler.create_maintenance_schedule([(pole, metrics)])
report = scheduler.generate_maintenance_report(schedule, budget_limit=100_000)
schedule.write_csv("maintenance_plan.csv")
```

`polerisk.load_data(path)` reads an inventory file into a Polars `LazyFrame`.
Runnable scripts for failure modes, inspection modelling and anomaly detection are in
[examples](https://github.com/kylejones200/polerisk/tree/main/examples).

## Data Requirements

`polerisk` works with standard pole inventory data:

Minimum Required Fields:
- Pole ID
- Location (latitude/longitude or address)
- Installation date or age
- Material type

Recommended Fields for Better Analysis:
- Inspection history
- Maintenance records
- Load data
- Weather exposure
- Soil conditions
- Previous failures

Supported Data Formats:
- CSV, Excel
- JSON, GeoJSON
- Shapefiles
- SQL databases
- REST APIs

## Use Cases

### Utility Companies
- Reduce unexpected outages by 40-60%
- Optimize maintenance budgets
- Prioritize inspections based on risk
- Comply with regulatory requirements

### Infrastructure Managers
- Long-term asset planning
- Capital expenditure optimization
- Risk-based decision making
- Performance benchmarking

### Risk Analysts
- Portfolio-level risk assessment
- Scenario analysis and modeling
- Cost-benefit analysis
- Regulatory reporting

## Performance

- Analyze 100,000+ poles in seconds
- Real-time risk scoring
- Parallel processing for large datasets
- Cloud-scalable architecture

## Support

- Documentation: [polerisk.readthedocs.io](https://polerisk.readthedocs.io/)
- Issues: [github.com/kylejones200/polerisk/issues](https://github.com/kylejones200/polerisk/issues)
- Discussions: [github.com/kylejones200/polerisk/discussions](https://github.com/kylejones200/polerisk/discussions)
- Contact: kyletjones@gmail.com

## Requirements

- Python 3.12 or higher
- Standard data science libraries (automatically installed)

## License

MIT License - Free for commercial and personal use.

---

Ready to optimize your pole maintenance?

```bash
uv pip install polerisk
```

Or clone the repository and use uv:

```bash
git clone https://github.com/kylejones200/polerisk.git
cd polerisk
uv sync
```

[Get Started](https://polerisk.readthedocs.io/quickstart) | [View Examples](https://github.com/kylejones200/polerisk/tree/main/examples) | [API Reference](https://polerisk.readthedocs.io/api)
