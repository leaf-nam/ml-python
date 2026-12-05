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

def loss_func(x, t):
    y = np.dot(x, W) + b
    return np.sum((t - y) ** 2) / len(x)

def predict(x):
    return np.dot(x, W) + b

loaded_data = np.loadtxt('./data', delimiter=" ", dtype=np.float32)
x_data = loaded_data[:, 0:-1]
t_data = loaded_data[:, [-1]]

W = np.random.rand(3, 1)
b = np.random.rand(1)
f = lambda x : loss_func(x_data, t_data)

learning_rate = 1e-2

print("W : " , W , ", b : " , b)

for step in range(6000):
    W -= learning_rate * numerical_derivative(f, W)
    b -= learning_rate * numerical_derivative(f, b)
    if (step % 500 == 0):
        print("step | W : ", W, ", b : " , b)

print("W : " , W , ", b : " , b)

print("predict 43: ", predict(43))
