from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np 
import pandas as pd 

###################### Prepare the data: ######################
# dropped columns for both the labeled and unlabeled data
datapath_train = "trainData/62_train.csv"
datapath_unlabeled = "trainData/62_test.csv"

df = pd.read_csv(datapath_train, header=None) # No headers in the data 
df_unlabeled = pd.read_csv(datapath_unlabeled, header=None)
classes = np.concatenate([np.repeat(0, 2500), np.repeat(1,2500)])
df["class"] = classes

cols_to_drop = [3, 22, 37, 42, 43, 66, 67]
df = df.drop(df.columns[cols_to_drop], axis=1)
df_unlabeled = df_unlabeled.drop(df_unlabeled.columns[cols_to_drop], axis=1)

X = df.drop(["class"], axis=1).to_numpy() 
y = df["class"].to_numpy() 
X_unlabeled = df_unlabeled.to_numpy() 


###################### RandomForestClassifier ######################

# Parameters for the RandomForestClassifier
max_depth = 16 
max_features = "sqrt" # in this case is about 8 
n_estimators = 125 
random_state = 42 

# split into test and train set for supervised learning and testing
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42, stratify=y) 

# Train the model
clf = RandomForestClassifier(n_estimators=n_estimators, max_features=max_features, max_depth = max_depth, random_state=random_state, min_samples_split=2)
clf = clf.fit(X_train,y_train)

# Get the training error (on the training data)
training_accuracy = clf.score(X_train, y_train)
training_error = 1 - training_accuracy
print(f"Training accuracy: {training_accuracy}")
print(f"Training error: {training_error}")

# Get the testing error (on the test slice)
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
error = 1 - accuracy
print(f"Testing accuracy: {accuracy}")
print(f"Testing error: {error}")


# we can also check the ratios of classes it would predict for the unlabeled data
# since this is our closest esimate, for we do not have the true labels.  
predictions = clf.predict(X_unlabeled)
nr_class_0 = predictions[predictions == 0].shape[0]
nr_class_1 = predictions[predictions == 1].shape[0]
p_class_0 = nr_class_0/predictions.shape[0]
p_class_1 = nr_class_1/predictions.shape[0]
print("ratio of the first class in the predictions of unlabeled data: ", p_class_0)
print("ratio of the second class in the predictions of unlabeled data: ", p_class_1)


labels = {"label": predictions}
df_labels = pd.DataFrame(labels)

# save the ONLY labels dataframe 
df_labels.to_csv('62_labels.csv', index=False, header=False)
print('labels saved to "62_labels.csv"')