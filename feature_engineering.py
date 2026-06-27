import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("data/titanic.csv")

# Missing values
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Feature Engineering
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
df['IsAlone'] = (df['FamilySize'] == 1).astype(int)

df['AgeGroup'] = pd.cut(
    df['Age'],
    bins=[0,12,18,35,60,100],
    labels=[0,1,2,3,4]
)

df['FarePerPerson'] = df['Fare'] / df['FamilySize']

# Convert categorical columns
df['Sex'] = df['Sex'].map({'male':0,'female':1})
df['Embarked'] = df['Embarked'].map({'S':0,'C':1,'Q':2})

features = [
    'Pclass',
    'Sex',
    'Age',
    'Fare',
    'FamilySize',
    'IsAlone',
    'AgeGroup',
    'FarePerPerson'
]

X = df[features]
y = df['Survived']

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train,y_train)

importance = pd.DataFrame({
    'Feature':features,
    'Importance':model.feature_importances_
})

importance = importance.sort_values(
    'Importance',
    ascending=False
)

print("\nFeature Importance:\n")
print(importance)

importance.to_csv(
    "feature_importance.csv",
    index=False
)

print("\nTask Completed Successfully")