# introduction to machine learning on median, mode, standard deviation, variance, percentiles
# from platform import machine


#  machine learning is a branch of artificial intelligence that focuses on building systems that can learn from and make decisions based on data. It involves various statistical techniques to analyze and interpret data, including measures of central tendency (like median and mode), measures of variability (like standard deviation and variance), and percentiles.
import numpy
speed=[99,86,87,88,86,103,87,94,78,77,85,86]
w=numpy.median(speed)
print("Median is:", w)


from scipy import stats
speed=[99,86,87,88,86,103,87,94,78,77,85,86]
w=stats.mode(speed)
print("mode is =", w)

import numpy
speed=[86,87,88,86,87,85,86]
w=numpy.std(speed)
print(w)

import numpy
speed=[99,86,87,88,86,103,87,94,78]
x=numpy.var(speed)
print(x)

import numpy
speed=[99,86,87,88,86,103,87,94,78]
X=numpy.std(speed)
print(X)

# concept of machine learning - percentiles
import numpy
age =[5,31,43,48,50,41,7,11,15,39,80,82,32,2,8,6,25,36,27,61,31]
x=numpy.percentile(age, 90)
print("90th percentile is:", x)

'''machine learning data distribution
is a way to understand how data points are spread out across a dataset. It helps in identifying patterns, trends, and anomalies in the data. Common techniques for analyzing data distribution include histograms, box plots, and density plots. Understanding the distribution of data is crucial for selecting appropriate machine learning algorithms and improving model performance.
'''

import numpy
x=numpy.random.normal(0, 1,100)
print(x)

import numpy
x = numpy.random.normal(0.0, 5.0, 250)
print(x)

import numpy
x = numpy.random.uniform(0.0, 5.0, 250)
print(x)

'''Histogram
is the most common way to visualize the distribution of a dataset. It divides the data into intervals (bins) and counts how many data points fall into each bin. 
Histograms help in understanding the shape, spread, and central tendency of the data. They are useful for identifying skewness, kurtosis, and potential outliers in the dataset.'''

import numpy
import matplotlib.pyplot as plt
x=numpy.random.uniform(0.0, 5.0, 25)
plt.hist(x, 5)
plt.show()

import sys
import numpy
import matplotlib.pyplot as plt

x = numpy.random.uniform(0.0, 5.0, 25000)
plt.hist(x, 5)

plt.show()

plt.savefig('histogram.png')
sys.stdout.flush()

'''machine learning-scatter plot
is a graphical representation of the relationship between two variables in a dataset. Each point on the scatter plot represents an observation, with its position determined by the values of the two variables. Scatter plots are
useful for identifying correlations, trends, and potential outliers in the data. They help in visualizing the strength and direction of relationships between variables, which is essential for selecting appropriate machine learning models and understanding the underlying patterns in the data.'''

import matplotlib.pyplot as plt
x=[5,7,8,7,2,17,2,9,4,11,12,9,6]
y=[99,86,87,88,100,86,103,87,94,78,77,85,86]
plt.scatter(x,y)
plt.show()

'''random data distribution is a way to generate synthetic datasets that 
mimic real-world data distributions. It is often used in machine learning for testing algorithms,
 validating models, and simulating scenarios where real data may be scarce or unavailable. Random data can be generated 
 using various statistical distributions, such as normal, uniform, or binomial distributions, depending on the characteristics of the data being modeled.'''

import numpy
import matplotlib.pyplot as plt
x=numpy.random.normal(5.0,1.0,1000)
y=numpy.random.normal(10.0,2.0,1000)
plt.scatter(x,y)
plt.show()

'''machine learning linear regression is a statistical method used to model the relationship between a dependent variable and one or more independent variables. 
It assumes a linear relationship between the variables and aims to find the best-fitting line that minimizes the difference between the predicted and actual values. 
Linear regression is widely used in machine learning for tasks such as prediction, forecasting, and understanding the impact of different factors on a target variable.'''

import matplotlib.pyplot as plt
x=[5,7,8,7,2,17,2,9,4,11,12,9,6]
y=[99,86,87,88,100,86,103,87,94,78,77,85,86]
plt.scatter(x,y)
plt.show()

# import scipy and draw a linear regression line

import matplotlib.pyplot as plt
from scipy import stats

x = [5,7,8,7,2,17,2,9,4,11,12,9,6]
y = [99,86,87,88,111,86,103,87,94,78,77,85,86]

slope, intercept, r, p, std_err = stats.linregress(x, y)

def myfunc(x):
 return slope * x + intercept

mymodel = list(map(myfunc, x))

plt.scatter(x, y)
plt.plot(x, mymodel)
plt.show()

'''Example Explained
Import the modules you need.

You can learn about the Matplotlib module in our Matplotlib Tutorial.

You can learn about the SciPy module in our SciPy Tutorial.

import matplotlib.pyplot as plt
from scipy import stats

Create the arrays that represent the values of the x and y axis:

x = [5,7,8,7,2,17,2,9,4,11,12,9,6]
y = [99,86,87,88,111,86,103,87,94,78,77,85,86]

Execute a method that returns some important key values of Linear Regression:

slope, intercept, r, p, std_err = stats.linregress(x, y)

Create a function that uses the slope and intercept values to return a new value. This new value represents where on the y-axis the corresponding x value will be placed:

def myfunc(x):
  return slope * x + intercept

Run each value of the x array through the function. This will result in a new array with new values for the y-axis:

mymodel = list(map(myfunc, x))

Draw the original scatter plot:

plt.scatter(x, y)

Draw the line of linear regression:

plt.plot(x, mymodel)

Display the diagram:

plt.show()

REMOVE ADS

R for Relationship
It is important to know how the relationship between the values of the x-axis and the values of the y-axis is, if there are no relationship the linear regression can not be used to predict anything.

This relationship - the coefficient of correlation - is called r.

The r value ranges from -1 to 1, where 0 means no relationship, and 1 (and -1) means 100% related.

Python and the Scipy module will compute this value for you, all you have to do is feed it with the x and y values.

Example
How well does my data fit in a linear regression?

from scipy import stats

x = [5,7,8,7,2,17,2,9,4,11,12,9,6]
y = [99,86,87,88,111,86,103,87,94,78,77,85,86]

slope, intercept, r, p, std_err = stats.linregress(x, y)

print(r)
Note: The result -0.76 shows that there is a relationship, not perfect, but it indicates that we could use linear regression in future predictions.

REMOVE ADS

Predict Future Values
Now we can use the information we have gathered to predict future values.

Example: Let us try to predict the speed of a 10 years old car.

To do so, we need the same myfunc() function from the example above:

def myfunc(x):
  return slope * x + intercept

Example
Predict the speed of a 10 years old car:

from scipy import stats

x = [5,7,8,7,2,17,2,9,4,11,12,9,6]
y = [99,86,87,88,111,86,103,87,94,78,77,85,86]

slope, intercept, r, p, std_err = stats.linregress(x, y)

def myfunc(x):
  return slope * x + intercept

speed = myfunc(10)

print(speed)
The example predicted a speed at 85.6, which we also could read from the diagram:


Bad Fit?
Let us create an example where linear regression would not be the best method to predict future values.

Example
These values for the x- and y-axis should result in a very bad fit for linear regression:

import matplotlib.pyplot as plt
from scipy import stats

x = [89,43,36,36,95,10,66,34,38,20,26,29,48,64,6,5,36,66,72,40]
y = [21,46,3,35,67,95,53,72,58,10,26,34,90,33,38,20,56,2,47,15]

slope, intercept, r, p, std_err = stats.linregress(x, y)

def myfunc(x):
  return slope * x + intercept

mymodel = list(map(myfunc, x))

plt.scatter(x, y)
plt.plot(x, mymodel)
plt.show()
Result:


And the r for relationship?

Example
You should get a very low r value.

import numpy
from scipy import stats

x = [89,43,36,36,95,10,66,34,38,20,26,29,48,64,6,5,36,66,72,40]
y = [21,46,3,35,67,95,53,72,58,10,26,34,90,33,38,20,56,2,47,15]

slope, intercept, r, p, std_err = stats.linregress(x, y)

print(r)
The result: 0.013 indicates a very bad relationship, and tells us that this data set is not suitable for linear regression.

'''

'''machine learning polynomial regression is a type of regression analysis that models the relationship between the independent variable and the dependent variable as 
an nth degree polynomial. It is used when the data shows a non-linear relationship, allowing for more flexibility in fitting the model to the data. Polynomial regression can 
capture complex patterns and trends in the data, making it useful for various applications in machine learning, such as predicting outcomes and understanding relationships between variables.'''

import numpy
import matplotlib.pyplot as plt

x = [1,2,3,5,6,7,8,9,10,12,13,14,15,16,18,19,21,22]
y = [100,90,80,60,60,55,60,65,70,70,75,76,78,79,90,99,99,100]

mymodel = numpy.poly1d(numpy.polyfit(x, y, 3))

myline = numpy.linspace(1, 22, 100)
plt.scatter(x, y)
plt.plot(myline, mymodel(myline))
plt.show()


'''Example Explained
Import the modules you need.

You can learn about the NumPy module in our NumPy Tutorial.

You can learn about the SciPy module in our SciPy Tutorial.

import numpy
import matplotlib.pyplot as plt

Create the arrays that represent the values of the x and y axis:

x = [1,2,3,5,6,7,8,9,10,12,13,14,15,16,18,19,21,22]
y = [100,90,80,60,60,55,60,65,70,70,75,76,78,79,90,99,99,100]

NumPy has a method that lets us make a polynomial model:

mymodel = numpy.poly1d(numpy.polyfit(x, y, 3))

Then specify how the line will display, we start at position 1, and end at position 22:

myline = numpy.linspace(1, 22, 100)

Draw the original scatter plot:

plt.scatter(x, y)

Draw the line of polynomial regression:

plt.plot(myline, mymodel(myline))

Display the diagram:

plt.show()


'''

