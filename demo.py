from numpy import *

def compute_error(b, m, points):
    #initialize error at 0
    total_error = 0
    for i in range(0, len(points)):
        # Get x value
        x = points[i, 0]
        # Get y value
        y = points[i, 1]
        # Calculate the total error
        total_error += (y - (m * x + b)) ** 2

    # Get the average error
    return total_error / float(len(points))

def gradient_descent_runner(points, initial_b, initial_m, learning_rate, num_iterations):
    # Starting b and m values
    b = initial_b
    m = initial_m

    # Gradient descent
    for i in range(num_iterations):
        #update b and m with the new more accurate b and m by performing this gradient step
        b, m = step_gradient(b, m, array(points), learning_rate)

    return [b, m]

# The magic happens here
def step_gradient(b_current, m_current, points, learning_rate):
    # Gradient starting points
    b_gradient = 0 # Note: Gradient means slope
    m_gradient = 0

    N = float(len(points))

    for i in range(0, len(points)):
        x = points[i, 0]
        y = points[i, 1]
        # Direction with respect to b and m
        # Computing partial derivative of our error function
        b_gradient += -(2/N) * (y - ((m_current * x) + b_current))
        m_gradient += -(2/N) * x * (y - ((m_current * x) + b_current))

    # update our b and m values using partial derivatives (after summing over all points)
    new_b = b_current - (learning_rate * b_gradient)
    new_m = m_current - (learning_rate * m_gradient)

    return [new_b, new_m]

def run():
    # Step 1 - collect our data
    points = genfromtxt('data.csv', delimiter=',')

    #Step 2 - define our hyperparameters
    # Note - hyperparameters are 'tuning knobs' that control how our model learns
    learning_rate = 0.0001 # How fast should our model converge on our optimal line?
    #y = mx + b (slope formula)
    initial_b = 0 # initial y-intercept guess
    initial_m = 0 # initial slope guess
    num_iterations = 1000 # How many times do we want to update our line?

    # Step 3 - train our model
    print(f"Starting gradient descent at b = {initial_b}, m = {initial_m}, error = {compute_error(initial_b, initial_m, points)}")
    b, m = gradient_descent_runner(points, initial_b, initial_m, learning_rate, num_iterations)

    print(f"Ending point at b = {b}, m = {m}, error = {compute_error(b, m, points)}")

if __name__ == "__main__":
    run()