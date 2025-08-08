if '__file__' in globals():
    import os, sys
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import math
from dezero import Function
from dezero import Variable
from dezero.utils import plot_dot_graph
def my_sin(x, theshold = 1e-150):
    y = 0.0
    for  i in range(1000000):
        c = (-1) ** i/math.factorial(2*i + 1)
        t = c * x ** (2*i + 1)
        print(t)
        y = y + t
        if abs(t.data) < theshold :
            break
    return y

class Sin(Function):
    def forward(self, x):
        y = np.sin(x)
        return y
    
    def backward(self, gy):
        x = self.inputs[0].data
        gx = gy*np.cos(x)
        return gx
    
def sin(x):
    return Sin()(x)

x = Variable(np.array(np.pi/4))
y = my_sin(x)
y.backward()

print(y.data)
print(x.grad)
plot_dot_graph(y)