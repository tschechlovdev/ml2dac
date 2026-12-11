# ML2DAC Modernization Plan

## Top-Level Overview
Modernize the ML2DAC (Meta-Learning to Democratize AutoML for Clustering Analyses) repository to run on Python 3.11+ with modern scientific computing libraries (`scikit-learn >= 1.5`, `numpy >= 1.26 / 2.0`, `pandas >= 2.0`, `ConfigSpace`, `pymfe`, and modern optimization engines such as `Optuna` / `SMAC`). Provide comprehensive automated testing via `pytest`, fix deprecated API usages and broken imports, supply a pre-packaged default Meta-Knowledge Repository (MKR) for out-of-the-box operation, and build an interactive Streamlit UI for synthetic data generation, visualization, and AutoML clustering experiments.

---

## Sub-Tasks

### Sub-Task 1: Repository Structure & Modern Python Packaging
- **Intent**: Establish a clean, modern Python project setup supporting Python 3.11+ with `pyproject.toml`, proper package namespaces, and up-to-date dependency declarations without deprecated version pinnings.
- **Expected Outcomes**:
  - Valid `pyproject.toml` with standard build backend (e.g. `hatchling` / `setuptools`).
  - Source tree organized cleanly under `src/ml2dac/`.
  - Clean editable installation (`pip install -e .` or `pip install -e ".[dev,ui]"`).
  - Modern dependencies: `scikit-learn>=1.5.0`, `numpy>=1.26.0`, `pandas>=2.0.0`, `pymfe>=0.4.2`, `optuna>=3.6.0`, `streamlit>=1.35.0`, `pytest>=8.0.0`, `plotly>=5.20.0`, `hdbscan>=0.8.38`.
- **Todo List**:
  1. Initialize `pyproject.toml` and standard package metadata.
  2. Set up package structure inside `src/ml2dac/` with proper sub-packages (`clustering_cs`, `cvis`, `meta_learning`, `optimizers`, `utils`, `ui`, `experiments`).
  3. Create `.gitignore` and modern configuration files (`pytest.ini`, etc.).
- **Relevant Context**: Original `setup.py` and `requirements.txt`.
- **Status**: `[x] done`

---

### Sub-Task 2: Modernize Core Modules & Fix Deprecated APIs
- **Intent**: Refactor and modernize legacy code, fixing deprecated scikit-learn, pandas, and KDTree imports, while preserving core algorithmic logic (CASH problem solving, warmstart selection, and CVI meta-prediction).
- **Expected Outcomes**:
  - `src/ml2dac/cvis/`: Modernized internal (Silhouette, Davies-Bouldin, Calinski-Harabasz, Dunn, DBCV, Coggins-Jain, COP) and external (ARI, AMI, Homogeneity, V-measure, Completeness, Fowlkes-Mallows) CVIs with safe handling of NaN/inf/single-cluster edge cases.
  - `src/ml2dac/clustering_cs/`: Scikit-learn 1.5+ compatible clustering algorithms (KMeans, MiniBatchKMeans, GMM, Agglomerative/Ward, Birch, Spectral, DBSCAN, MeanShift, AffinityPropagation) with unified hyperparameter space and configuration execution.
  - `src/ml2dac/meta_learning/`: Modernized `MetaFeatureExtractor` (fixed `sklearn.neighbors.KDTree` imports, robust `pymfe` extraction, Hopkins statistic calculation) and `ApplicationPhase` (fixed pandas DataFrame indexing, modern dictionary serialization).
  - `src/ml2dac/optimizers/`: Flexible optimizer engine supporting both modern Bayesian optimization via `Optuna` (TPE/CMA-ES/GP) and `SMAC`, allowing seamless execution across macOS and Linux.
- **Todo List**:
  1. Port and modernize CVI implementations (`cvis/cvi_handler.py`, `dunn_index.py`, `coggins_jain.py`, `cop_index.py`).
  2. Port and modernize Clustering Configuration Space (`clustering_cs/config_space.py`).
  3. Port and modernize MetaFeatureExtractor (`meta_learning/meta_feature_extractor.py`) and Hopkins metric calculation.
  4. Implement unified `Optimizer` abstraction with modern `OptunaOptimizer` (supporting warmstart seeds and configuration constraints) and `SMACOptimizer`.
  5. Port and modernize `ApplicationPhase` and `LearningPhase` pipelines.
  6. Provide a pre-built minimal Meta-Knowledge Repository (MKR) dataset and KDTree so `ApplicationPhase` runs immediately without full offline re-training.
- **Relevant Context**: `src/MetaLearning/ApplicationPhase.py`, `src/ClusteringCS/ClusteringCS.py`, `src/ClusterValidityIndices/CVIHandler.py`, `src/Optimizer/OptimizerSMAC.py`.
- **Status**: `[x] done`

---

### Sub-Task 3: Comprehensive Automated Testing Suite
- **Intent**: Build a full `pytest` suite ensuring all components work reliably, covering unit tests, edge cases, and end-to-end integration tests as mandated by project rules.
- **Expected Outcomes**:
  - Unit tests for all individual CVIs (internal & external) on known synthetic cluster topologies.
  - Unit tests for algorithm execution across all 9 clustering algorithms from hyperparameter configurations.
  - Unit tests for meta-feature extraction (pymfe, landmarking, autocluster, hopkins).
  - Unit tests for similar dataset retrieval via KDTree and CVI prediction.
  - Integration tests verifying end-to-end AutoML optimization on synthetic datasets (`make_blobs`, `make_moons`, `make_circles`) with warmstart vs coldstart validation.
  - All tests passing with high code coverage.
- **Todo List**:
  1. Write `tests/test_cvis.py` for internal and external validity indices and edge case handling.
  2. Write `tests/test_clustering_cs.py` testing config spaces, parameter mapping, and estimator fitting.
  3. Write `tests/test_meta_feature_extractor.py` verifying pymfe groups and KDTree queries.
  4. Write `tests/test_optimizers.py` testing optimization loops, incumbent retrieval, and history logging.
  5. Write `tests/test_application_phase.py` verifying full ML2DAC AutoML clustering pipeline.
  6. Execute test suite and verify clean passes without warnings or failures.
- **Relevant Context**: Global rule `always-write-tests.md`.
- **Status**: `[x] done`

---

### Sub-Task 4: Interactive Streamlit UI for Synthetic Data Testing
- **Intent**: Create an intuitive, modern Streamlit UI allowing interactive synthetic dataset generation, visualization, configuration of ML2DAC parameters, live optimization execution, and comparative evaluation.
- **Expected Outcomes**:
  - Interactive web interface runnable via `streamlit run src/ml2dac/ui/app.py` or entry point CLI `ml2dac-ui`.
  - Dataset Generator panel:
    - Scikit-learn data generators: `make_blobs`, `make_moons`, `make_circles`, `make_classification`, Anisotropic Blobs, Varied Variance Blobs.
    - Interactive parameter controls: sample count, feature count, noise, cluster count, random seed.
    - Custom dataset upload support (CSV/Numpy).
  - AutoML Configuration panel:
    - Select CVI strategy (Auto-predict CVI via Meta-Learning vs manual selection).
    - Configure warmstart count, optimizer iterations, search space pruning (limit CS).
    - Select optimizer backend (Optuna Bayesian TPE / SMAC / Random Search).
  - Visualization & Results panel:
    - Interactive 2D/3D scatter plots comparing raw data, ground truth labels, and predicted cluster labels.
    - Real-time optimization progress, best discovered algorithm & hyperparameter incumbent.
    - Convergence curve (CVI score vs iteration).
    - Benchmark summary table with multiple CVI scores (Silhouette, Davies-Bouldin, Calinski-Harabasz, DBCV) and ARI/AMI if ground truth exists.
- **Todo List**:
  1. Implement dataset generator module `ui/data_generator.py` with standard sklearn synthetic distributions.
  2. Implement interactive visualization components with Plotly (`ui/visualizations.py`).
  3. Implement main Streamlit application layout (`ui/app.py`).
  4. Add CLI entrypoint in `pyproject.toml` (`ml2dac-ui`).
  5. Test UI startup, user interactions, dataset generation, and execution workflows.
- **Relevant Context**: Sub-Task 1, 2, and 3 outputs.
- **Status**: `[x] done`

---

### Sub-Task 5: Documentation, Verification & Polishing
- **Intent**: Provide comprehensive documentation, quickstart examples, and final end-to-end verification.
- **Expected Outcomes**:
  - Updated `README.md` with installation guide, CLI usage, Python API examples, and UI instructions.
  - Standalone example script (`examples/demo_clustering.py`).
  - Clean test verification across the entire repository.
- **Todo List**:
  1. Create `examples/demo_clustering.py` demonstrating basic and advanced programmatic API usage.
  2. Update `README.md` with architecture overview, installation instructions, and UI screenshot/guide.
  3. Run full verification (linting, pytest test suite, UI sanity check).
- **Relevant Context**: Project README and examples.
- **Status**: `[x] done`
