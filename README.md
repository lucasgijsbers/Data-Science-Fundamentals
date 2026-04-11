# Data-Science-Fundamentals Mid Term Project
Repository for the course: Data Science Fundamentals, University of Bern

**Background Questions:**

*Which packages are available for ML? Describe the pros and cons and document the availability.*

| Package | Primary use case | Pros | Cons | 
| :--- | :--- | :--- | :--- |
| PyTorch | Research, LLMs, & <br> Modern Production | Intuitive: "Pythonic" design. <br> Dynamic: Excellent for debugging. <br> Hegemony: Most 2026 research papers use it. | Slightly less efficient <br> for very old legacy mobile/edge <br> hardware compared to TFLite. |
| TensorFlow | Enterprise & <br> Mobile Deployment | Production Ready: Best-in-class MLOps (TFX) <br> Edge: Dominates mobile/IoT via TFLite. | Steeper learning curve; rigid "graph" <br> logic can be harder to debug than PyTorch. |
| Keras 3 | Multi-Backend <br> Modeling | Flexibility: One code base runs <br> on PyTorch, JAX, or TensorFlow. <br> Simplicity: High-level API | Can lack the granular, "low-level" <br> control  required for bleeding-edge <br> architectural research |
| JAX | High-Performance <br> Computing | Speed: Optimized for TPUs  and massive scale. <br> Functional: Great for complex math/physics ML. | Not a "framework" but a library; <br> requires a shift in mindset <br> to functional programming. |

*What is Chembl? How do you access it?*

ChEMBL is a manually curated database of bioactive molecules with drug-like properties. It brings together chemical, bioactivity and genomic data to aid the translation of genomic information into effective new drugs. Acces to ChEMBL and all its data via www.ebi.ca.uk/chembl

*What is machine learning, and how does it differ from traditional programming?*

Machine learning can be described as a subfield of AI that focuses on building systems that learn from data rather then following pre-set instructions. The main differences between machine learning and traditional programming are: <br> Traditional programming: Human creates the rules by turnig logic into code. <br> Machine learning: Human provides the data and the computer dicovers the logic themselfes.

*What are the key concepts and techniques in machine learning?*

Foundational learning paradigms: Supervised learning, unsupervised learning, reinforcement learning <br> Core Techniques & Architectures: Neural Networks & Deep Learning, Ensemble Methods <br> Modern Techniques: Fine-Tuning, Retrieval augmented generation (RAG), Quantization <br> Key Mathematical Concepts: Linear algebra, Probability & statistics, Optimisation <br> Machine learning operations (MLOps): Data cleaning, Feature engineering, Model monitoring

*What are the different types of machine learning algorithms?*

| Type | Goal | Data Type| Real-World Example |
| :--- | :--- | :--- | :--- |
| Supervised | Predict specific labels/values | Labeled (Answers provided) | Credit scoring, Face detection | 
| Unsupervised | Find hidden patterns | Unlabeled (No answers) | Customer segmentation, Fraud detection | 
| Reinforcement | Learn a sequence of actions | Trial and Error | Robotics, Autonomous driving| 
| Deep Learning | Solve high-complexity tasks | Raw pixels, Audio, Text | ChatGPT, Real-time translation |

*What are the common applications of machine learning?*

Modern day applications of machine learning: <br> - Healthcare (Medical imaging, diagnostics, drug discovery) <br> - Finances (e. g. Fraud detection) <br> - E-commerce <br> - In daily life (Real life translations, virtual assistants) <br> - Security (e. g. cyber space)

*How do you evaluate the performance of a machine learning model?*

Evaluating classification (categories): <br> - Accuracy <br> - Precision <br> - Recall <br> - F1 score <br> - AUC-ROC <br> Evaluating Regression (numbers): <br> - Mean absolute error <br> - Mean squared error <br> - R-squared <br> Evaluating generative AI (LLMs & agents): <br> - Groundedness <br> - BLEU/ROUGE <br> - Task completion rate <br> MLOps: <br> - Data Drift <br> - Latency <br> - Fairness/Bias

*How do you prepare data for use in a machine learning model?*

Correct and clean your data, preform distribution checks (some kind of visualisation), transform your data according to the kind of algorithm you want to use, do data splitting and address any data imbalances.

*What are some common challenges in machine learning, and how can they be addressed?*

| Challenge |	Quick Fix	| Long-term Strategy |
| :--- | :--- | :--- |
| Messy Data	| Outlier removal |	Automated data validation pipelines |
| Model Drift |	Manual retrain | MLOps monitoring with auto-retraining |
| Bias | Re-weighting data | Diverse data collection & bias audits |
| High Costs | Quantization | Efficient architecture selection (e.g., LoRA) |
| Complexity | Documentation | MLOps (Model Registries & Versioning) |

*What are some resources and tools available to help you learn and practice machine learning?*

For the fundamentals: DeepLearning.AI (Coursera) Machine Learning Specialization <br> For coders: Fast.ai - Practical Deep Learning <br> For Advanced Theory: MIT OpenCourseWare (6.036) <br> For 2026 Trends: Google AI Essentials <br> Some platforms for practice: Kaggle, Hugging Face or Dataquest / DataCamp <br> Some developement tools: VS Code + GitHub Copilot, Google Colab or PyTorch
