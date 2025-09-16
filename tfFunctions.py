
import tensorflow as tf

def add(a,b):
    return a+b

z= add(5,6)
print(z)

@tf.function
def add(a,b):
    print("Addition")
    tf.print("AdditionTensor")
    return a+b

x= tf.constant(5)
y= tf.constant(6)
z= add(x,y)
print(z)

x= tf.constant(2)
y= tf.constant(6)
z= add(x,y)
print(z)

@tf.function
def f(n):
    if n==0:
        print("Tacer has the value 0" , n)
        tf.print("Tacer has the value 0", n)
    elif n==1:
        print("Tacer value 1" , n)
        tf.print("Tacer has the value 1" , n)
    elif n>=2:
        print("Tacer value 2" , n)
        tf.print("Tacer value 2" , n)

f(1)
f(tf.constant(0))
f(tf.constant(10))