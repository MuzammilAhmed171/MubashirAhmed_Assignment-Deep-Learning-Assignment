import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import seaborn as sns

# using openml dataset
print("downloading fashion mnist...")
X, y = fetch_openml('Fashion-MNIST', version=1, return_X_y=True, as_frame=False)

# normalizing
X = X / 255.0

print("splitting...")
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("training neural network...")
# using simple MLP
nn = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=20, verbose=True)
nn.fit(x_train, y_train)

preds = nn.predict(x_test)
score = accuracy_score(y_test, preds)

print("Final accuracy:", score)

# saving logs
f = open('model_summary.txt', 'w')
f.write(f"NN Model Accuracy: {score}")
f.close()

# plot
plt.plot(nn.loss_curve_)
plt.title("Loss vs Iteration")
plt.savefig("training_history.png")
print("plot saved")
