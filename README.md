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

---

**Questions to the tutorial**

*What is in the training set, how big is it?*

We've got a ChEMBL data set of experimentally measured drug like molecules. The file contains 6 columns (smiles, standard value, standard units, target_chembl_id and molecule_chembl_id + unnamed index column) and exactly 179,872 rows (molecule measurements).

*What modifications do you need to do to the data set to perform the tutorial.*

To succesfully perform the tutorial, some structural modifications are necessary. The unnamed index column must be dropped as it is not of use for our tutorial. Most importantly, because the original kinase.csv data set contains multiple kinase targets we must pick one in order to be able to run this code (pick the most common target) and we have to convert the  activity to the target format used by the model (pIC50). Finally, we have to add SMILES validation before fingerprinting.

*What is a test set? Any other types of set?*

Test set: A portion of the data kept completely separate from training, used only at the end to evaluate how well the model generalizes to unseen data. <br> Other common sets:

- Training set → used to fit the model (learn patterns)
- Validation set → used to tune hyperparameters and monitor overfitting
- Test set → used once for final evaluation

*Before starting describe with 1-2 sentences, in your own words, what is done in each of the cells?*

"1) Imports all the notebooks necessary. 2) Defines the notebooks directory and a subfolder so that later cells can read files relative to the notebook location. 3) Loads the csv data file and resets the index. 4) Prints the dataframe shape and `df.info()` so you can see row count, column names, dtypes, and missingness. 5) Runs `df.head()` to show example rows which is just a safety check to make sure that the data loaded correctly and contains the columns expected by later cells. 6) This keeps only the necessary columns used for further evaluation. 7) Defines a helper function that turns a `SMILES` string into a fingerprint vector using `RDKit`. 8) Applies `smiles_to_fp` to every `canonical_smiles` entry and stores the result in a new `fingerprints_df` column, then prints the resulting shape and previews the first rows. 9) Uses `train_test_split` to split fingerprints and pIC50 into training and test sets with a 70/30 split and `random_state=42`. 10) Defines the neural network architecture. 11) Sets the training hyperparameters. 12) Trains the models for different batch sizes. 13) Plots the training/validation losses. 14) Evaluates the trained model on the test set. 15) Generates predictions on the test set. 16) Creates scatter plot of predicted vs true test pIC50. 17) Loads external unlabeled compounds. 18) Fingerprints the external set. 19) Predicts pIC50 for the external compounds. 20) Ranks and show the top 3 predicted actives.
