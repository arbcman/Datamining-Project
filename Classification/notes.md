# NOTES on the Project


## NSL-KDD (the data set used in the script)

- Each row represents a network connection 
- Each row described by *41* input features
- lable and difficulty scors droped because it is metadata not real-time traffic

## Classes

### normal 

- legitmate network traffic

### dos 

- Flooding a target to exhaust resources and block legitimate users

### probe

- Reconnaissance and scanning to gather network/port info before an attack

### r2l (Remote to Local)

- An attacker without a local account sends packets over the network to exploit a service or guess passwords to gain local access (e.g., bruteforcing )

### u2r (USER to ROOT)

- An attacker already has a normal local account and exploits a vulnerability to escalate privileges to administrator/root ( e.g., privEsc  )


## Code Pipline (Step-by-Step)

4-Stages in <"script".py>

### Data cleaning ( drop_duplicates )

- Removes dups connections so the model doesn't memorize repeated rows.

### Nominal vs. Target Encoding (OneHotEncoder vs.LabelEncode)

- prot_type, srvice and flag are `nominal` (no natural ranking) so we use *OneHotEncoder* to turn em into `binary` columns. 
- using *LabelEncoder* on features would trick distance models into thinking UDP (2)> TCP(1).
- *LabelEncoder* is used only on target y (dos,normal,probe,r2l,u2r).

### Feature Scaling (StandardScaler)

- Centers numeric columns around mean 0 with standard deviation 1. 
- we fit *StandardScaler* only on `X_train` and apply `.transform()` to `X_test` to prevent data leakage.

### Pipline and ColumnTransformer

- Bundles imputation,scaling,encoding and classifier together so exact same transformations run cleanly without mixing columns.


## Each Algo. used

### Decision Tree ( criterion="entropy")

- Splits data recursively using the feature with the highest Information Gain
- Easy to interpret, though a single tree can overfit.

### Random Forest

- An ensemble of many Decision Trees trained on random subsets of data/features that vote together
- reducin overfitting compared to a single tree

### KNN (K-Nearest Neighbors)

- A lazy, distance-based learner—it stores training points and classifies a new connection by majority vote of its $K=5 closest neighbors using Euclidean distance

### SVM (Support Vector Machine)

- Finds the maximum-margin hyperplane separating classes. Because attack boundaries aren't flat straight lines, the RBF kernel trick maps features implicitly into a higher-dimensional space where classes become separable

### Gaussian Naive Bayes (GaussianNB)

- that assumes features are conditionally independent given the class.
- Fast, but loses accuracy when traffic features strongly correlate.



## math

true / false -> the data is retrieve
should / shouldn't be retrieved


pos / neg -> model retrieved or not 

- accuracy = (TP + TN) / (ALL)

- missClassification Rate = (FP + FN) / (ALL)

- precission = 
    correctly classified actual pos /
    everything classified as pos
    = (TP) / (TP + FP)

- Recall ( Sensitivity or True pos rate)= 
    correctly classified actual pos /
    all actual pos
    = (TP) / (TP + FN)

- F1 score 
( balancing between precission and recall) 
    = (2 * Pressision * Recall) /
        (Pressision + Recall)
    - f1 score is high 
        the balance (P and R both high)
    - meanwhile its low there is a tradoff between recall and precission

    # Algos

## Naive Bayes Classifier
- Supervised learning Algo.
- Based on Bayes Theorem(how to update the probability of a hypothesis (or class) when new evidence comes in.) and used for classification  problemas.
- Helps in buillding the fast machine learning models that can make quick predictions.
-It predicts on the basis of the prob of an object.
- naive Bayes classifier assumes that all
features in the input data are independent of
each other, which is often not true in real-world
scenarios.
### How Does Naive Bayes Algorithm Work?
- Step 1: Convert the data set into a frequency table
- Step 2: Create Likelihood table by finding the probabilities
- Step 3: Use Naive Bayesian equation to calculate the posterior(Posterior Prob=(Class Prior*likelihood)/Predictor Prior Prob).
### Use in Code
- from sklearn.naive_bayes import GaussianNB
- training and evaluation loop-->pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
- "prep" runs preprocessor (which imputes missing values, scales numbers with StandardScaler, and one-hot encodes categorical columns).
- "clf" runs the current model (clf), which is GaussianNB() when the loop is on "GaussianNB".

## K-Nearest Neighbour Classifier
- Supervised, learning algorithm that classifies a new, unseen data
instance based on the classes of its nearest neighbouring instances in the
training dataset.
- Non Parametric - Unlike parametric models (such as logistic regression), KNN
does not compress training data into fixed-weight coefficients,
- Lazy learner (or case-based learner): it just stores the training data. At prediction
time, it looks at the k closest training points to the query and takes a majority vote
of their labels.
- Data instances that are close to each other in the feature space are likely to belong
to the same class.(Tell me who your neighbours are, and I'll tell you who you are).