import tensorflow as tf
from tensorflow import keras 
import numpy as np

ConstantInitializer = tf.constant_initializer(22)
#  It will return the Address
print(ConstantInitializer)
print("Value of ConstantInitializer",ConstantInitializer.value)

# variable
a = tf.Variable(9)
b = tf.Variable(11)
print("Variables a , b")
print(a)
print(b)

print(b+a.value())

# When you do any operation it will return as a tensor
print("Addition of a and b",a+b)

b = tf.Variable(69)
print("Value of b",b)

# if you want not to change the datatype of variable in tensor use assign keyword

b.assign_add(-1)
print("Value of b",b)

# conversion of variable in numpy

b.numpy()
print("NumpyValue of b",b)

MatrixA = tf.constant([1,2,3,4,5,6,4,2], shape =[8,] )
print("MatrixA"  , MatrixA)
MatrixB = tf.constant([1,2,3,4,5,6,4,2], shape =[4,2] )
print("MatrixB"  , MatrixB)

# reshapeTheMatrixB

MatrixB = tf.reshape(MatrixB, [2,4])
print("Reshape MatrixB"  , MatrixB)

# matrixMultiplication
print("Matrix Multiplication" , tf.matmul(MatrixB,tf.transpose(MatrixB)))
MatrixB = tf.reshape(MatrixB , [4,2])
print("Reshape MatrixB"  , MatrixB)

# mXn * nXm N Col Mul with N Row

print("Transpose of MatrixB" , tf.transpose(MatrixB))

# Transpose and reshape behave in two Different Results

print("Transpose of MatrixB" , tf.linalg.matrix_transpose(MatrixB))

MatrixC = tf.constant([1,2,3,4,5,6,4,2], shape =[4,2] )
print("Mul Result of MatrixA, MatrixB ",tf.matmul(MatrixB ,MatrixC, transpose_b=True))

print(MatrixC)
tf.convert_to_tensor(MatrixC)
print("Convert to tensor" , MatrixC)

# inverse, min mix function of tensor

# youCanNotpass the DirectMatrix Instead had to pass the Values
tf.linalg.inv(tf.constant([4,1,2 , 4,5,2 ,2,12,23], shape =[3,3] ,dtype = 'float32'))
# Inverse Must be on non zero determinant Matrix

tf.linalg.det(tf.constant([4,1,2 , 4,5,2 ,2,12,23], shape =[3,3] ,dtype = 'float32'))

MatrixE =tf.constant([4,1,2 , 4,5,2 ,2,12,23], shape =[3,3] ,dtype = 'float32') 
print(tf.reduce_max(MatrixE))
print(tf.reduce_mean(MatrixE))

# Tensor is immutable
# rank 0 Tensor
rnk0t=tf.constant(3)
print(rnk0t)
# Rank 1 Tensor, it has no axis
rnk1t=tf.constant([1,2,4,5,2])
print(rnk1t)

rnk2t = tf.constant([[1,2,3],[4,5,6]], dtype=tf.int16)
print(rnk2t)

rnk3t = tf.constant([[[1,2,3],[4,5,6]],[[6,7,4],[9,4,1]],[[6,7,4],[9,4,1]]], dtype=tf.int32)
print(rnk3t)

print(rnk3t.dtype)
print(rnk3t.ndim)
print(rnk3t.shape)
print(rnk3t.shape[1])
print(tf.size(rnk3t))
print(tf.rank(rnk3t))

rnk4t = tf.constant([[[1,2,3],[4,5,6],[3,2,5]],[[6,7,4],[9,4,1],[3,2,5]],[[6,7,4],[9,4,1],[3,2,5]],[[6,7,4],[9,4,1],[3,2,5]]], dtype=tf.int32)
print(rnk4t)
print(tf.rank(rnk4t))
print(rnk4t.shape)

reshaped = tf.reshape(rnk4t, [6, 6])
print("Reshaped Tensor : ", reshaped)
print(reshaped.shape)
# TesnorMul
xMul = tf.constant([1,2,3])
y = tf.constant(2)
print("MulValue : ", xMul*y)

nums = tf.constant([[1,2,3,4,5],[5,3,2,1,4]])
print("Nums : ", nums)
print("Nums Shape : ", tf.add(nums,3))

print("Nums Mean" , tf.reduce_mean(nums , axis=0))

print("Nums ConCat : ", tf.concat([nums,[[1,4,9,3,2]]], axis= 0))

# raggedTensor which does not require the all values in Symmetry to be of same length

digits = tf.ragged.constant([[1, 2, 3], [4, 5], [6, 7, 8, 9]])
print(digits)

words = tf.ragged.constant([["hi", "hello"], ["hey", "howdy"], ["hey there"],[ "is anyone there"]])
print(words)

substr = tf.ragged.map_flat_values(lambda x: tf.strings.substr(x, 1, 2), words)

print("SubStr of Words:", substr)

# variables are nothing but tensors they can be modified by tensorflow functions

my_tensor = tf.constant([[1,2,3] , [4,5,6]])
print("My Tensor : ", my_tensor)

var1 = tf.Variable(my_tensor)

var2 = tf.Variable([True,False,False,True])
print("Var2 :" , var2)

var1.numpy()
print("var2 dtype : " ,  var2.dtype )

var3 = tf.convert_to_tensor(var1)
print("var3 :", var3)

my_tensor = tf.constant([[1,2,3] , [4,5,6]])
print("My Tensor : ", my_tensor)

var1 = tf.Variable(my_tensor)

var2 = tf.Variable([True,False,False,True])
print("Var2 :" , var2)

var1.numpy()
print("var2 dtype : " ,  var2.dtype )

var3 = tf.convert_to_tensor(var1)
print("var3 :", var3)

# replace the value by assign

var1.assign([[6,7,8], [9,10,11]])
print(var1)

var1[0].assign([6,7,8])
print(var1)

var1.assign_add([[1,1,1],[1,1,1]])
print(var1)

aVar = tf.Variable(my_tensor, name='var')
bVar = tf.Variable(my_tensor - 3, name='var')

print("aVar : ", aVar)
print("bVar : ", bVar)

# TEST
# ConstantInitializer

test1= tf.constant([100,200,300])
print("Test1 : ",test1)
print("Test1 dtype : ", test1.dtype)
print("test1 Shape: ", test1.shape)

test2= tf.constant([[1,2,3],[4,5,6]])
print("Test2 : ",test2)
print("Test2 Shape : ",test2.shape)

# test3 = tf.Variable([1,2,3],[9,8,7])
# test3.assign_add([1,1,1] ,[1,1,1])
# print("Test1 : ",test1)

test3 = tf.constant(np.random.rand(2,3))
print("Test3 : ",test3)


test4 = tf.constant(np.random.rand(2,3))
print("Test4 : ",test4)

result_tensor = tf.add(test3,test4)
print("Result Tensor : ", result_tensor)

zerotensor = tf.zeros(shape = (3,3), dtype = tf.float32)
print("Zero Tensor : ", zerotensor)
updateTensor = tf.constant(9.0)
zerotensor= zerotensor + updateTensor
print("Updated Zero Tensor : " , zerotensor)

vector1 = tf.constant([1,2,3], dtype=tf.float32)

vector2 = tf.constant([1,2,3], dtype=tf.float32)

dotProduct = tf.reduce_prod(tf.multiply(vector1,vector2))
dotProduct.numpy()
print("Dot Product : ", dotProduct)

# variables can be modified by assignFunction but not the constant 
# random Normal create the tensor variable 
matrixVariable = tf.Variable(tf.random.normal(shape=(3,3)))
print("matrixVariable :",matrixVariable)

# to add sub mul div the varible and constant they must be in the same data type and in numpy form 

# changeing the datatype of the tensor 

const1 = tf.constant([1,2,3],dtype=tf.float32) 
print(const1.numpy())

tf.cast(const1, dtype=tf.int32)

str_learner = tf.constant(["Hi MATalogics"], dtype=tf.string)
print("String Tensor : ", str_learner.numpy()[0].decode())