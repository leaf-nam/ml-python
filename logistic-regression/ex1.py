import numpy as np

def y(x):
    return x**2

def numerical_derivative(f, x):
    
    h = 1e-4
    grad = np.zeros_like(x)
    
    it = np.nditer(x, flags=['multi_index'], op_flags=['readwrite'])

    while not it.finished:
        idx = it.multi_index
        tmp_val = x[idx]
        x[idx] = float(tmp_val) + h
        fx1 = f(x)

        x[idx] = float(tmp_val) - h
        fx2 = f(x)

        grad[idx] = (fx1 - fx2) / (2 * h)
        x[idx] = tmp_val
        it.iternext()

    return grad

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def loss_func(x, t):
    delta = 1e-7
    z = np.dot(x, W) + b
    y = sigmoid(z)
    return -np.sum(t * np.log(y + delta) + (1 - t) * np.log(1 - y + delta)) 

def predict(x):
    return (sigmoid(np.dot(x, W) + b) >= 0.5).astype(int)

data = np.loadtxt('logistic_train.txt', delimiter=" ", dtype=np.float32)
x_data = data[:, 0:-1] 
t_data = data[:, [-1]]

W = np.random.rand(2, 1)
b = np.random.rand(1)
f = lambda x : loss_func(x_data, t_data)

learning_rate = 1e-3

print("W : " , W , ", b : " , b)

for step in range(28000):
    W -= learning_rate * numerical_derivative(f, W)
    b -= learning_rate * numerical_derivative(f, b)
    if (step % 500 == 0):
        print("step | W : ", W, ", b : " , b)

print("W : " , W , ", b : " , b)

test_data = np.loadtxt('logistic_test.txt', delimiter=" ", dtype=np.float32)
x_data = test_data[:, 0:-1] 
t_data = test_data[:, [-1]]

for step in range(x_data.shape[0]):
    print("result : ", x_data[step], " -> ", predict(x_data[step]), " | ans : ", t_data[step])
