# QuantumMed AI: Hybrid Quantum-Classical Machine Learning Platform for Early Disease Detection & Explainability

**Major Project I (AL-705)**  
Submitted in partial fulfillment of the requirements  
For the degree of  
**BACHELOR OF TECHNOLOGY**  
*(CSE, Artificial Intelligence and Machine Learning)*

*by*  
`[Team Member 1 Name]` (`[Enrolment No.]`)  
`[Team Member 2 Name]` (`[Enrolment No.]`)  
`[Team Member 3 Name]` (`[Enrolment No.]`)  
`[Team Member 4 Name]` (`[Enrolment No.]`)  

*Under the guidance of*  
**Prof. `[Guide Name]`**  

**Department of Computer Science & Engineering**  
**Baderia Global Institute of Engineering and Management, Jabalpur**  
**RAJIV GANDHI PRODYOGIKI VISHWAVIDYALAYA, BHOPAL (M.P.)**  
**December 2026**

---

## CERTIFICATE

This is to certify that the Major Project I report entitled **"QuantumMed AI: Hybrid Quantum-Classical Machine Learning Platform for Early Disease Detection & Explainability"** submitted by **`[Team Member 1 Name]`**, **`[Team Member 2 Name]`**, **`[Team Member 3 Name]`**, and **`[Team Member 4 Name]`** has been carried out under my guidance and supervision. The project report is approved for submission towards partial fulfillment of the requirement for the award of degree of **Bachelor of Technology in Computer Science & Engineering**, specialization in **Artificial Intelligence and Machine Learning** from **"Rajiv Gandhi Proudyogiki Vishwavidyalaya, Bhopal (M.P.)"**.

| | |
| :--- | :--- |
| **Prof. `[Guide Name]`** | **Dr. Vishal Paranjape** |
| Project Guide | HoD, Dept of Allied Branches |

---

## DECLARATION

We hereby declare that the project entitled **"QuantumMed AI: Hybrid Quantum-Classical Machine Learning Platform for Early Disease Detection & Explainability"** which is being submitted in partial fulfillment of the requirement for award of the Degree of Bachelor of Engineering in Computer Science and Engineering to **"RAJIV GANDHI PROUDYOGIKI VISHWAVIDYALAYA, BHOPAL (M.P.)"** is an authentic record of our own work done under the guidance of **Prof. `[Guide Name]`**, Department of Computer Science & Engineering, **Baderia Global Institute of Engineering and Management, Jabalpur**.

**Dated:** `[DD/MM/YYYY]`  
**Place:** Jabalpur (M.P.)

- `[Team Member 1 Name]` (`[Enrolment No.]`)
- `[Team Member 2 Name]` (`[Enrolment No.]`)
- `[Team Member 3 Name]` (`[Enrolment No.]`)
- `[Team Member 4 Name]` (`[Enrolment No.]`)

---

## ACKNOWLEDGEMENT

We sincerely express indebtedness to our esteemed and revered guide **Prof. `[Guide Name]`** of Department of Computer Science & Engineering for his/her invaluable guidance, supervision, and encouragement throughout the work; without his/her kind patronage and guidance the project would not have taken shape.

We take this opportunity to express a deep sense of gratitude to **Dr. Vishal Paranjape**, Head of Department of Allied Branches, for his encouragement and kind approval. Also, we thank him for providing the computer lab facility. We would like to express our sincere regards to him for advice and counseling from time to time.

We owe sincere thanks to all the faculties in the Department of Computer Science & Engineering for their advice and counseling from time to time.

---

## ABSTRACT

In modern healthcare analytics, early and accurate disease risk screening relies on extracting subtle, non-linear relationships across high-dimensional clinical biomarkers. **QuantumMed AI** presents the design and implementation of a full-stack, multi-paradigm **Hybrid Quantum-Classical Machine Learning (QML)** research platform engineered for early disease classification, empirical benchmarking, and transparent model explainability. The system currently unifies three distinct clinical disease pipelines—**Breast Cancer (Wisconsin Diagnostic Breast Cancer – WDBC)** with 30 nuclear morphometry features, **Cardiovascular Disease** with 11 clinical and lifestyle biomarkers, and **Alzheimer's Disease** supporting dual configurations (**Full Assessment** with 32 features and **Reduced Screening** with 22 features).

The platform integrates classical machine learning baselines (Logistic Regression, Support Vector Machine, Random Forest, XGBoost, and a Classical Deep Neural Network) alongside pure quantum classifiers (Qiskit **QSVM** with `ZZFeatureMap` quantum kernels and **VQC**) and **Hybrid Classical-Quantum Neural Networks (CQC)** built with **PyTorch** and **PennyLane** (`StronglyEntanglingLayers` 4-qubit parameterized quantum circuits). To ensure rigorous scientific reproducibility, all deployed models use frozen checkpoints verified via SHA-256 integrity hashes and evaluated across 5 random seeds with bootstrap confidence intervals.

A core pillar of QuantumMed AI is **Explainable AI (XAI)** and automated clinical document ingestion. Every prediction studio connects to local and global **SHAP** (Kernel SHAP and Permutation SHAP) attribution studios that quantify how individual biomarkers push a prediction toward positive or negative risk. Furthermore, an automated **Multi-Disease Clinical Report Extraction** engine (`pdf-parse`, CSV, JSON, and text) extracts structured biomarkers directly from uploaded patient lab reports and routes them to the appropriate disease inference studio.

The system is architected as a decoupled three-tier microservices stack: a **React 18 + Tailwind CSS** interactive client (featuring an SVG **Human Body Explorer**, **Model Comparison**, **Quantum Research** workspace, and **Role-Based Access Control** for Users, Researchers, and Admins), an **Express.js / Node.js** API gateway with JWT authentication and MongoDB persistence, and a **Python FastAPI** ML inference microservice. By uniting quantum-classical modeling, XAI transparency, and production-grade web engineering, QuantumMed AI serves as an extensible academic benchmark and decision-support research platform.

---

## TABLE OF CONTENTS

| Chapter / Section | Title |
| :--- | :--- |
| **Chapter 1** | **Introduction** |
| 1.1 | Introduction |
| 1.2 | System Requirement Specification |
| **Chapter 2** | **Project Planning** |
| 2.1 | Project Planning and Scheduling |
| 2.2 | Project Development Approach |
| 2.3 | Software Process Models |
| **Chapter 3** | **System Requirements Study** |
| 3.1 | User Characteristics |
| 3.2 | Hardware and Software Requirements |
| **Chapter 4** | **System Analysis** |
| 4.1 | System Analysis |
| 4.2 | Requirement of New System |
| 4.3 | Feasibility Study |
| **Chapter 5** | **UML Designing** |
| 5.1 | Use Case Diagram |
| 5.2 | Class Diagram |
| 5.3 | ER Diagram |
| 5.4 | Data Flow Diagram |
| **Chapter 6** | **System Design** |
| 6.1 | Data Dictionary / Database Files |
| 6.2 | Database |
| **Chapter 7** | **Testing** |
| 7.1 | Testability |
| 7.2 | Test Plan |
| 7.3 | Testing Methods |
| **Chapter 8** | **UI Interface** |
| 8.1 | Labeled Snapshots of Entire Project UI in sequence of the flow |
| **Chapter 9** | **Limitations / Future Enhancements** |
| 9.1 | Limitations |
| 9.2 | Future Enhancements |
| **Chapter 10** | **Conclusion** |
| **Chapter 11** | **References** |

---

# CHAPTER 1: INTRODUCTION

## 1.1 Introduction

Early detection of chronic and life-threatening diseases—such as breast cancer, cardiovascular disease, and neurodegenerative disorders like Alzheimer's disease—substantially improves patient prognosis and treatment outcomes. Traditional clinical decision-support tools often rely on single-paradigm statistical models that operate as opaque "black boxes" and lack standardized empirical comparison against emerging computational paradigms.

**QuantumMed AI** is an academic machine-learning research platform that bridges **Classical Machine Learning**, **Deep Neural Networks**, and **Quantum Machine Learning (QML)** within a unified web-based intelligence environment. Using variational quantum circuits (PennyLane `StronglyEntanglingLayers` and Qiskit `ZZFeatureMap`), the platform investigates how quantum state-space feature embeddings complement classical neural encoders on tabular medical datasets.

To address clinical interpretability and workflow usability, QuantumMed AI pairs real-time inference with **SHAP (SHapley Additive exPlanations)** waterfall and global feature-importance visualizations, an interactive **Human Body Explorer**, an automated **PDF/Report Biomarker Extractor**, and downloadable/printable **Clinical Research Reports**. Strict research disclaimers and privacy-by-design persistence (storing prediction metadata without raw patient features unless explicitly consented) ensure ethical scientific evaluation.

## 1.2 System Requirement Specification

### 1.2.1 Functional Requirements
1. **Authentication & Role-Based Access Control (RBAC):** Support JWT-based registration and login for `user`, `researcher`, and `admin` roles with protected routes.
2. **Multi-Disease Inference Studios:**
   - **Breast Cancer (WDBC):** 30 nuclear morphometry features across Classical, Hybrid QNN, and Pure Quantum models.
   - **Cardiovascular Disease:** 11 personal, clinical, and lifestyle biomarkers evaluated via the deployed PyTorch + PennyLane Hybrid QNN.
   - **Alzheimer's Disease:** Dual-configuration inference (`full_assessment` with 32 features and `reduced_screening` with 22 features).
3. **Unified Clinical Report Extraction:** Parse uploaded `.pdf`, `.txt`, `.csv`, and `.json` lab reports, display editable extraction checkpoints, and pre-fill the target studio.
4. **Explainability (SHAP) Studios:** Compute and visualize local feature attributions and global feature rankings for all three diseases.
5. **Benchmarking & Research Analytics:** Display 5-seed repeated experiment results, ROC-AUC metrics, paired statistical comparisons, and quantum circuit diagrams.
6. **Report Generation & Export:** Generate printable PDF and downloadable HTML clinical research reports for predictions across all three disease modules.

### 1.2.2 Non-Functional Requirements
- **Performance:** Classical and Hybrid QNN inference latency under 500 ms for single-patient requests; Vite-bundled SPA for responsive UI rendering.
- **Security & Privacy:** Helmet HTTP headers, CORS policies, rate limiting (`express-rate-limit`), bcrypt password hashing, internal service token (`x-internal-token`) between Node API and Python ML service, and SHA-256 checkpoint integrity verification.
- **Reliability:** Graceful in-memory fallback when MongoDB Atlas is offline, plus Docker Compose orchestration for reproducible deployment.

---

# CHAPTER 2: PROJECT PLANNING

## 2.1 Project Planning and Scheduling

The project was executed over a 16-week academic semester divided into five structured milestones:

| Phase | Duration | Key Deliverables |
| :--- | :--- | :--- |
| **Phase 1: Literature Review & Dataset Curation** | Weeks 1–3 | Acquisition and preprocessing of WDBC (569 samples), Cardiovascular (70,000 samples), and Alzheimer's datasets; train/validation/test splits. |
| **Phase 2: Classical & Quantum Model Engineering** | Weeks 4–7 | Training of Logistic Regression, SVM, RF, XGBoost, Classical DNN, Qiskit QSVM/VQC, and PennyLane Hybrid QNN; 5-seed benchmarking and SHA-256 freezing. |
| **Phase 3: Backend Microservices & XAI Integration** | Weeks 8–11 | FastAPI ML inference service (`:8000`), SHAP explainability services, Node.js/Express gateway (`:5000`), MongoDB schemas, and PDF extraction parser. |
| **Phase 4: Frontend UI/UX & Visualization** | Weeks 12–14 | React + Tailwind CSS glassmorphic UI, Prediction Studios, SHAP charts (Recharts), Human Body Explorer, and PDF/HTML report export. |
| **Phase 5: Integration Testing & Documentation** | Weeks 15–16 | End-to-end API testing, integrity verification, Docker Compose packaging, and Major Project I report preparation. |

## 2.2 Project Development Approach

QuantumMed AI adopts a **Modular Microservices & Research-First Engineering Approach**:
- **Separation of Concerns:** The React frontend handles presentation and interactive visualization; the Node.js/Express API manages authentication, validation (Zod), report parsing, and MongoDB persistence; the Python FastAPI service isolates PyTorch, PennyLane, Qiskit, and SHAP computations.
- **Frozen Model Governance:** Production inference loads frozen model weights and scalers verified against SHA-256 checksums in `selection_bundle.json` / `frozen_model.py` so web predictions exactly match published benchmark metrics.

## 2.3 Software Process Models

The team followed an **Iterative Agile-Incremental Process Model**:
- Each disease module (Breast Cancer → Cardiovascular → Alzheimer's) was delivered as a complete vertical slice: dataset preprocessing → model training & benchmarking → FastAPI endpoint → Node.js proxy & validation → React Prediction & SHAP studio.
- Short weekly sprints enabled continuous feedback from the project guide and rapid UI/UX refinement (e.g., adding the Unified Report Upload modal and Human Body Explorer).

---

# CHAPTER 3: SYSTEM REQUIREMENTS STUDY

## 3.1 User Characteristics

| User Role | Description & Technical Profile | Accessible Capabilities |
| :--- | :--- | :--- |
| **Standard User (Patient / Clinician)** | Medical students, clinicians, or evaluators using the web interface without writing code. | Dashboard, Body Explorer, all 3 Prediction Studios, PDF Report Upload, SHAP Explainability, personal History, and Report Download. |
| **Researcher** | AI/ML and Quantum Computing researchers analyzing model behavior and statistical rigor. | All User features plus **Research Workspace** (`/research`), paired 5-seed statistics, raw evaluation runs, and Quantum Research circuit analysis. |
| **Administrator** | System maintainer overseeing platform health, user roles, and governance. | All Researcher features plus **Admin Console** (`/admin`) for user management, model registry toggles, and audit telemetry. |

## 3.2 Hardware and Software Requirements

### 3.2.1 Hardware Requirements
- **Development / Local Execution:** Intel Core i5 / AMD Ryzen 5 (or higher), 8 GB RAM minimum (16 GB recommended for SHAP & PennyLane statevector simulation), 5 GB free disk space.
- **Client Browser Device:** Any modern desktop, laptop, or tablet with minimum 1280×720 resolution for optimal multi-panel studio viewing.

### 3.2.2 Software Requirements
- **Operating System:** Windows 10/11, Linux (Ubuntu 22.04+), or macOS.
- **Frontend Stack:** Node.js v18+, React 18.3, Vite 6.0, Tailwind CSS 3.4, Recharts 2.15, Lucide React, Axios.
- **Node.js API Gateway:** Express.js 4.x, Mongoose (MongoDB Atlas / local MongoDB 7.0), Zod, Multer, `pdf-parse`, JSON Web Tokens (`jsonwebtoken`), `bcryptjs`.
- **Python ML Microservice:** Python 3.11+, FastAPI, Uvicorn, PyTorch, PennyLane, Qiskit / Qiskit Machine Learning, Scikit-learn, XGBoost, SHAP, Pandas, NumPy, Joblib.
- **Containerization (Optional):** Docker & Docker Compose v2+.

---

# CHAPTER 4: SYSTEM ANALYSIS

## 4.1 System Analysis

Existing medical ML prototypes typically suffer from three limitations:
1. **Single-Disease & Single-Model Silos:** Models are isolated in Jupyter notebooks without a unified API or comparative baseline.
2. **Lack of Explainability:** End users receive a binary risk score without understanding which clinical biomarkers drove the prediction.
3. **Manual Data Entry Friction:** Entering 11 to 32 clinical features manually from lab PDFs is slow and error-prone.

QuantumMed AI resolves these gaps by wrapping frozen classical, hybrid, and quantum models behind a validated REST architecture, pairing every prediction with SHAP attributions, and automating biomarker extraction from uploaded PDF/CSV/JSON reports.

## 4.2 Requirement of New System

The new system is required to provide:
- A **single unified web portal** where classical, hybrid quantum-classical, and pure quantum models can be executed and compared empirically.
- **Automated PDF clinical report parsing** with human-in-the-loop editable checkpoints before inference.
- **Reproducible, integrity-verified inference** (`SHA-256` verification of model weights and benchmark scripts).
- **Instant printable/downloadable clinical research reports** across all disease modules.

## 4.3 Feasibility Study

- **Technical Feasibility:** Verified using mature open-source ecosystems (React, Express, FastAPI, PyTorch, PennyLane, Qiskit, MongoDB). The 4-qubit PennyLane quantum circuit executes on a CPU statevector simulator in under 400 ms per sample, requiring no physical QPU hardware.
- **Operational Feasibility:** A single-command launcher (`start_all.ps1` / `docker-compose.yml`) starts all services simultaneously. Users interact through an intuitive browser interface with preset sample profiles and a `Ctrl+K` Quick Jump command palette.
- **Economic Feasibility:** Built entirely on open-source software and free-tier cloud/local databases (MongoDB Atlas / local Docker MongoDB), incurring zero licensing cost.
- **Ethical & Legal Feasibility:** Prominent research disclaimers (`RESEARCH PLATFORM NOTICE`) clarify that the system is strictly for academic evaluation and not an approved clinical diagnostic device.

---

# CHAPTER 5: UML DESIGNING

## 5.1 Use Case Diagram

```mermaid
flowchart LR
    User(["Standard User / Clinician"])
    Researcher(["Researcher"])
    Admin(["Administrator"])

    subgraph QuantumMed["QuantumMed AI Platform"]
        UC1(["Register / Login (JWT)"])
        UC2(["Upload Clinical PDF Report"])
        UC3(["Run Disease Prediction (BC / Cardio / Alzheimers)"])
        UC4(["Inspect SHAP Explainability"])
        UC5(["Explore Human Body Explorer"])
        UC6(["Download / Print Research Report"])
        UC7(["View 5-Seed Benchmarks & Quantum Circuits"])
        UC8(["Manage Users & Model Registry"])
    end

    User --> UC1
    User --> UC2
    User --> UC3
    User --> UC4
    User --> UC5
    User --> UC6

    Researcher --> User
    Researcher --> UC7

    Admin --> Researcher
    Admin --> UC8
```

## 5.2 Class Diagram

```mermaid
classDiagram
    class User {
        +ObjectId _id
        +String name
        +String email
        +String passwordHash
        +String role
        +String gender
        +String institution
        +Boolean isActive
        +comparePassword()
    }

    class Disease {
        +ObjectId _id
        +String name
        +String slug
        +String status
        +Number featureCount
        +Object datasetInfo
    }

    class ModelRegistry {
        +ObjectId _id
        +String modelName
        +String slug
        +String diseaseSlug
        +String modelType
        +String framework
        +Object metrics
        +Boolean isActive
    }

    class Prediction {
        +ObjectId _id
        +ObjectId user
        +String diseaseSlug
        +String modelSlug
        +String modelParadigm
        +String predictedClass
        +Number predictionScore
        +Number inferenceTimeMs
    }

    class Report {
        +ObjectId _id
        +ObjectId user
        +ObjectId prediction
        +String title
        +Mixed explanationSummary
        +Mixed modelMetricsSnapshot
        +String status
    }

    User "1" --> "*" Prediction : creates
    User "1" --> "*" Report : owns
    Prediction "1" --> "0..1" Report : generates
    Disease "1" --> "*" ModelRegistry : registers
```

## 5.3 ER Diagram

```mermaid
erDiagram
    USERS ||--o{ PREDICTIONS : submits
    USERS ||--o{ REPORTS : owns
    PREDICTIONS ||--o| REPORTS : compiles
    DISEASES ||--o{ MODEL_REGISTRIES : defines

    USERS {
        objectId _id PK
        string name
        string email UK
        string role
        string gender
        boolean isActive
    }
    DISEASES {
        objectId _id PK
        string slug UK
        string name
        string status
        int featureCount
    }
    MODEL_REGISTRIES {
        objectId _id PK
        string slug UK
        string diseaseSlug FK
        string modelType
        string framework
        boolean isActive
    }
    PREDICTIONS {
        objectId _id PK
        objectId user FK
        string diseaseSlug
        string modelSlug
        string predictedClass
        float predictionScore
        float inferenceTimeMs
    }
    REPORTS {
        objectId _id PK
        objectId user FK
        objectId prediction FK
        string title
        string status
        date generatedAt
    }
```

## 5.4 Data Flow Diagram (Level 0 & Level 1)

### Level 0 DFD (Context Diagram)
```mermaid
flowchart LR
    U["User / Researcher / Admin"] -->|"Biomarkers / PDF Report / Auth"| S(("0.0 QuantumMed AI Platform"))
    S -->|"Prediction, SHAP Attribution & PDF Report"| U
    S <-->|"Read/Write Records"| DB[("MongoDB Store")]
```

### Level 1 DFD (Internal Processing)
```mermaid
flowchart TD
    U["Client Browser (React SPA)"] -->|"1. Auth & API Requests"| GW["1.0 Node.js API Gateway (:5000)"]
    U -->|"2. Upload PDF/CSV/JSON"| EXT["2.0 Report Extraction Service"]
    EXT -->|"Extracted Biomarkers"| U
    GW <-->|"JWT, History, Registry"| DB[("MongoDB")]
    GW -->|"3. Validated Feature Payload"| ML["3.0 Python FastAPI ML Service (:8000)"]
    ML -->|"Load Frozen Weights & Scaler"| ART[("Frozen Checkpoints & Artifacts")]
    ML -->|"4. Prediction + SHAP Values"| GW
    GW -->|"JSON Response"| U
```

---

# CHAPTER 6: SYSTEM DESIGN

## 6.1 Data Dictionary / Database Files

### 6.1.1 `users` Collection (`User.js`)
| Field | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `_id` | ObjectId | Primary Key | Auto-generated unique identifier |
| `name` | String | Required, 2–100 chars | Full name of user/researcher |
| `email` | String | Required, Unique, Lowercase | Login email address |
| `passwordHash` | String | Required, `select: false` | Bcrypt-hashed password |
| `role` | String | Enum: `admin`, `researcher`, `user` | RBAC authorization role |
| `gender` | String | Enum: `male`, `female`, `other` | Personalizes Human Body Explorer |
| `institution` | String | Optional, max 150 chars | Hospital or academic affiliation |
| `isActive` | Boolean | Default `true` | Account status flag |

### 6.1.2 `modelregistries` Collection (`ModelRegistry.js`)
| Field | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `slug` | String | Required, Unique, Indexed | Model identifier (e.g., `classical-dnn`, `hybrid-qnn`) |
| `modelName` | String | Required | Display name of the model |
| `diseaseSlug` | String | Required, Indexed | Target disease (`breast-cancer-wdbc`, `cardiovascular`, `alzheimers`) |
| `modelType` | String | Enum: `classical`, `quantum`, `hybrid` | Computational paradigm |
| `framework` | String | Enum: `scikit-learn`, `xgboost`, `qiskit`, `pennylane`, `pytorch` | Underlying ML/QML library |
| `version` | String | Default `1.0.0` | Frozen checkpoint version |

### 6.1.3 `predictions` Collection (`Prediction.js`)
| Field | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `user` | ObjectId | Ref: `User`, Required | Owner of the prediction record |
| `diseaseSlug` | String | Required, Indexed | Disease pipeline executed |
| `modelSlug` | String | Required | Model checkpoint used |
| `modelParadigm` | String | Enum: `classical`, `quantum`, `hybrid` | Paradigm category |
| `predictedClass` | String | Required | Classification label (`Benign`/`Malignant`, `Positive`/`Negative`) |
| `predictionScore` | Number | Required, 0–1 | Positive class probability |
| `inferenceTimeMs` | Number | Optional | Execution latency in milliseconds |

### 6.1.4 `reports` Collection (`Report.js`)
| Field | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `user` | ObjectId | Ref: `User`, Required | Report owner |
| `prediction` | ObjectId | Ref: `Prediction`, Required | Linked prediction record |
| `title` | String | Default `QuantumMed AI Research Report` | Report heading |
| `explanationSummary` | Mixed | Optional | Serialized SHAP attribution payload |
| `modelMetricsSnapshot` | Mixed | Optional | Benchmark metrics at generation time |
| `status` | String | Enum: `pending`, `generated`, `failed` | Report compilation status |

## 6.2 Database

QuantumMed AI uses **MongoDB** (via Mongoose ODM) as its primary document store, configured to run either on **MongoDB Atlas** or a containerized **MongoDB 7.0** instance (`docker-compose.yml`).
- **Privacy-by-Design:** Raw clinical feature vectors are **not** persisted in `predictions` by default; Alzheimer's inference additionally enforces an explicit `consent_to_store` opt-in flag.
- **Resilient Fallback:** If MongoDB is unreachable during local evaluation, the Node.js API gracefully operates in **In-Memory / Stateless mode** (indicated by the Navbar telemetry pill) so inference and PDF report generation remain uninterrupted.

---

# CHAPTER 7: TESTING

## 7.1 Testability

QuantumMed AI is designed for deterministic testability:
- **Frontend:** Modular React components built and verified via Vite (`npm run build`).
- **Node.js API:** Route, validator (Zod), and PDF extraction (`reportExtractionService.js`) tests executable via Node/Jest.
- **Python ML Service:** Frozen model integrity checks (`verify_integrity()` using SHA-256 hashes of weights and scripts) and deterministic inference tests for all three diseases.

## 7.2 Test Plan

| Test ID | Module | Test Scenario | Expected Result | Status |
| :--- | :--- | :--- | :--- | :--- |
| **TC-01** | Auth & RBAC | Login with Researcher/Admin/User credentials | Returns valid JWT and enforces role-protected routes | **Passed** |
| **TC-02** | Breast Cancer ML | Submit Benign & Malignant WDBC presets | Predicts Benign / Malignant with frozen checkpoint | **Passed** |
| **TC-03** | Cardiovascular ML | `POST /api/cardiovascular/predict` via Node → FastAPI | Hybrid QNN returns probability, class, and latency | **Passed** |
| **TC-04** | Alzheimer's ML | Test `full_assessment` High-Risk & Healthy presets | High Risk → Positive (`89.99%`); Healthy → Negative (`5.55%`) | **Passed** |
| **TC-05** | PDF Extraction | Upload positive/negative sample PDFs for all 3 diseases | Extracts 30/30 (BC), 11/11 (Cardio), 32/32 (Alzheimers) | **Passed** |
| **TC-06** | Report Export | Click Save PDF Report / Download File in all studios | Generates print-ready PDF dialog and `.html` file | **Passed** |
| **TC-07** | Frontend Build | Run `vite build` in `frontend/` | 2082 modules bundled with exit code `0` | **Passed** |

## 7.3 Testing Methods

1. **Unit Testing:** Isolated verification of regex biomarker extractors (`processUploadedReport`), Zod request schemas, and preprocessor scaling pipelines.
2. **Integration Testing:** End-to-end verification of React (`:3000`) → Vite Proxy → Express API (`:5000`) → FastAPI ML Microservice (`:8000`) request/response cycles.
3. **Integrity & Reproducibility Testing:** Automated SHA-256 verification of frozen model checkpoints, scalers, and benchmark scripts on service initialization.
4. **UI & Responsive Testing:** Layout verification across desktop (`1280px–1920px`), tablet, and mobile viewports (including Navbar framing and `Ctrl+K` Quick Jump palette).

---

# CHAPTER 8: UI INTERFACE

## 8.1 Labeled Snapshots of Entire Project UI in Sequence of the Flow

*(Note: Insert captured screenshots from the running application at `http://127.0.0.1:3000` in the sequence below when printing the final hardbound copy.)*

1. **Snapshot 8.1 – Authentication Screen (`/login` & `/register`):** Glassmorphic login/registration card with role-based demo quick-fill buttons (`Researcher`, `Admin`) and password visibility toggle.
2. **Snapshot 8.2 – Platform Dashboard (`/`):** Quantum-grid hero banner, live Platform Architecture telemetry panel, 4 KPI Metric Cards, 3-step clinical-quantum workflow strip, Disease Modules Catalog, and Paradigm Architecture cards.
3. **Snapshot 8.3 – Unified Multi-Disease Report Upload Modal:** Drag-and-drop PDF/CSV/JSON uploader in the Navbar that extracts biomarkers across Breast Cancer, Cardiovascular, and Alzheimer's simultaneously with editable checkpoints.
4. **Snapshot 8.4 – Breast Cancer Prediction Studio (`/predict`):** Model selector (Classical, Hybrid QNN, Pure Quantum), 30 morphometric inputs, and diagnostic output with SHAP & Report links.
5. **Snapshot 8.5 – Cardiovascular Prediction Studio (`/cardiovascular/predict`):** 11 clinical biomarkers, PennyLane Hybrid QNN risk gauge with threshold marker, SHAP button, and **Save PDF Report / Download File** actions.
6. **Snapshot 8.6 – Alzheimer's Prediction Studio (`/alzheimers/predict`):** Dual-configuration toggle (`Full Assessment` 32 features vs `Reduced Screening` 22 features), grouped clinical tabs, and **Save PDF Report / Download File** actions.
7. **Snapshot 8.7 – SHAP Explainability Studios (`/explainability`, `/cardiovascular/explainability`, `/alzheimers/explainability`):** Local feature contribution waterfall bars and global SHAP importance rankings.
8. **Snapshot 8.8 – Interactive Human Body Explorer (`/body-explorer`):** Gender-aware anatomical SVG explorer linking Brain, Heart, and Breast organs directly to their respective AI studios.
9. **Snapshot 8.9 – Benchmarking & Quantum Research (`/benchmarking`, `/quantum`, `/comparison`):** Comparative Recharts bar charts, 5-seed statistical tables, and 4-qubit circuit specifications.
10. **Snapshot 8.10 – History & Printable Clinical Research Report (`/history`, `/reports/:id`):** Saved prediction audit log and print-ready clinical report artifact.

---

# CHAPTER 9: LIMITATIONS / FUTURE ENHANCEMENTS

## 9.1 Limitations
1. **Quantum Simulation Overhead:** Quantum circuits currently execute on classical statevector simulators (PennyLane `default.qubit` and Qiskit Aer) rather than physical NISQ quantum hardware, limiting practical qubit counts to 4 qubits.
2. **Tabular-Only Clinical Inputs:** Current deployed pipelines process structured tabular biomarkers and text-based PDFs; raw medical imaging (DICOM/MRI/histopathology slides) is not yet ingested directly in the web inference studios.
3. **Academic Research Scope:** Models are trained on public benchmark cohorts (WDBC, Kaggle Cardiovascular, synthetic Alzheimer's data) and are not clinically validated for real-world hospital diagnosis.

## 9.2 Future Enhancements
1. **Multimodal MRI & Histopathology Vision:** Integrate CNN/ViT encoders for Alzheimer's MRI slices (`alzheimers_mri` dataset) and breast histopathology images.
2. **Real QPU Cloud Execution:** Connect Qiskit Runtime / IBM Quantum backends to benchmark noisy hardware execution with error mitigation against noiseless simulation.
3. **OCR Support for Scanned PDFs:** Add Tesseract / Vision-OCR fallback in `reportExtractionService.js` for image-only scanned hospital lab reports.
4. **FHIR / HL7 EHR Integration:** Export and import patient biomarkers using standard HL7 FHIR JSON resources.

---

# CHAPTER 10: CONCLUSION

**QuantumMed AI** successfully demonstrates how classical machine learning, deep neural networks, and variational quantum-classical architectures can be unified into a single, reproducible, and explainable medical research platform. By supporting three high-impact disease domains—Breast Cancer, Cardiovascular Disease, and Alzheimer's Disease—alongside automated PDF biomarker extraction, interactive SHAP explainability, an anatomical Human Body Explorer, and instant printable clinical research reports, the project bridges the gap between experimental Quantum Machine Learning notebooks and practical, user-centric software engineering.

---

# CHAPTER 11: REFERENCES

1. Bergholm, V., et al. (2018). *PennyLane: Automatic differentiation of hybrid quantum-classical computations.* arXiv:1811.04968.
2. Qiskit Contributors (2023). *Qiskit: An Open-source Framework for Quantum Computing.* DOI: 10.5281/zenodo.2573505.
3. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions (SHAP).* Advances in Neural Information Processing Systems (NeurIPS), 30.
4. Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). *Nuclear feature extraction for breast tumor diagnosis.* IS&T/SPIE International Symposium on Electronic Imaging.
5. Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.* NeurIPS, 32.
6. FastAPI Documentation – https://fastapi.tiangolo.com/
7. React & Vite Documentation – https://react.dev/ & https://vite.dev/
8. MongoDB & Mongoose ODM Documentation – https://www.mongodb.com/docs/
