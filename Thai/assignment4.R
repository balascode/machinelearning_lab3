#' # Assignment 4. Neural networks
#'
#' ## Learning the sine function
#'
#' A neural network is trained to approximate the sine function. A total of 500 observations are generated from a uniform distribution on the interval $[0,10]$, where the response variable is obtained by applying the sine function to each observation. The first 25 observations are used for training and the remaining 475 for testing.
#'
#' The neural network consists of one hidden layer with 10 hidden units, logistic activation functions and a linear output layer.

#+ a4_task1, include=FALSE
library(neuralnet)
set.seed(1234567890)

Var <- runif(500, 0, 10)
mydata <- data.frame(Var, Sin = sin(Var))
tr <- mydata[1:25, ]
te <- mydata[26:500, ]

## Random initialization of the weights and biases in the interval [-1, 1]
# Hidden layer: 10 neurons, each with 1 weight (only 1 feature) and 1 bias
# Output layer: 1 neuron with 10 weights and 1 bias
# Number of trainable parameters: (1 + 1)*10 + (10 + 1)*1 = 31
winit <- runif(31, -1, 1)

# Train the neural network using the training data
nn <- neuralnet(formula = Sin ~ Var, data = tr, hidden = 10, 
                startweights = winit, act.fct = "logistic", linear.output = TRUE)

pred <- predict(object = nn, newdata = te["Var"])  

#+ a4_task1_plot, echo = FALSE, fig.width =6.4, fig.height=4, fig.cap="Training data, test data and neural network predictions using logistic activation."
# Plot the training observations
plot(tr$Var, tr$Sin,
     cex = 2, col = "black",
     xlim = c(0, 10), ylim = range(c(mydata$Sin, pred)),
     xlab = "x", ylab = "sin(x)",
     main = "Neural network with logistic activation")

# Add the observed test values
points(te$Var, te$Sin, col = "blue", cex = 1)

# Add the predicted test values
points(te$Var, pred, col = "red", cex = 1)

# Add a legend
legend(x = "bottomright",
       legend = c("Training", "Test", "Predicted"),
       col = c("black", "blue", "red"),
       pch = 1,
       bty = "n")

#' The predicted values closely follow the observed test values across most of the interval $[0,10]$, indicating that the neural network successfully approximates the sine function despite being trained on only 25 observations. The largest deviations occur approximately between $x=5$ and $x=6.8$, where the model tends to underestimate the true values. This may be explained by the limited number of training observations in this region. Overall, the model demonstrates good predictive performance within the considered interval.
#'
#' ## Activation functions
#'
#' The analysis in Question 1 is repeated using three different activation functions: linear, ReLU and softplus. The same training and test sets, network architecture and initial weights are used to investigate how the choice of activation function affects the predictive performance.
#'
#' The three activation functions are defined as $$h_1(x)=x,\qquad h_2(x)=\max\{0,x\},\qquad h_3(x)=\ln(1+\exp(x)).$$

#+ a4_task2, include=FALSE
## Define the custom activation functions
linear <- function(x) x
softplus <- function(x) log(1 + exp(x))

# neuralnet::neuralnet uses act.deriv.fct <- Deriv::Deriv(act.fct). 
# Deriv::Deriv(\(x) pmax(0, x)) gives an error. 
# The symbolic differentiation rule is not predefined for pmax()
relu <- function(x) (x + abs(x)) / 2


# Train the neural network with linear activation
nn_linear <- neuralnet(formula = Sin ~ Var, data = tr, hidden = 10,
                       startweights = winit, act.fct = linear, linear.output = TRUE)

# Train the neural network with ReLU activation
nn_relu <- neuralnet(formula = Sin ~ Var, data = tr, hidden = 10,
                     startweights = winit, act.fct = relu, linear.output = TRUE)

# Train the neural network with softplus activation
nn_softplus <- neuralnet(formula = Sin ~ Var, data = tr, hidden = 10,
                         startweights = winit, act.fct = softplus, linear.output = TRUE)

# Predict the sine values for the test observations
pred_linear <- predict(object = nn_linear, newdata = te["Var"])
pred_relu <- predict(object = nn_relu, newdata = te["Var"])
pred_softplus <- predict(object = nn_softplus, newdata = te["Var"])

#+ a4_task2_plot, echo=FALSE, fig.cap="Comparison of neural network predictions using logistic, linear, ReLU and softplus activation functions."

# A common plotting function to avoid repeating the same code
plot_nn <- function(predictions, title) {
  plot(tr$Var, tr$Sin,
       cex = 2, col = "black",
       xlim = c(0, 10), ylim = common_ylim,
       xlab = "x", ylab = "sin(x)",
       main = title)
  
  points(te$Var, te$Sin, col = "blue", cex = 1)
  points(te$Var, predictions, col = "red", cex = 1)
  
  legend(x = "bottomright",
         legend = c("Training", "Test", "Predicted"),
         col = c("black", "blue", "red"),
         pch = 1,
         bty = "n",
         cex = 0.7)
}

# Use the same vertical axis limits for all four plots to facilitate comparison
common_ylim <- range(c(mydata$Sin, pred, pred_linear, pred_relu, pred_softplus))

# Display the four models in a 2 by 2 plotting layout
old_par <- par(mfrow = c(2, 2))

plot_nn(pred, "Logistic activation")
plot_nn(pred_linear, "Linear activation")
plot_nn(pred_relu, "ReLU activation")
plot_nn(pred_softplus, "Softplus activation")

# Restore the original plotting settings
par(old_par)
#'
#' The linear activation function performs poorly since a composition of affine transformations remains affine, making the network unable to capture the nonlinear relationship. The ReLU activation function produces a piecewise linear approximation but fails to capture the oscillating shape of the sine function adequately. Both logistic and softplus activation functions provide smooth nonlinear approximations with considerably better predictive performance. Softplus appears to perform best in this experiment, particularly between $x=5$ and $x=6.8$, where the logistic model tends to underestimate the true values. Since all models use the same training data, initial weights, network architecture and optimization algorithm, the observed differences can be attributed to the choice of activation function and its effect on the optimization process. However, this does not necessarily imply that softplus is generally superior to the other activation functions.
#'
#' ## Predicting outside the training interval
#'
#' To investigate the extrapolation ability of the neural network trained in question (1), 500 new observations are sampled uniformly from the interval $[0,50]$. The sine function is applied to each observation, and predictions are obtained using the previously trained neural network without updating its weights and biases.

#+ a4_task3, include=FALSE
set.seed(12345)
Var_new <- runif(500, 0, 50)
newdata <- data.frame(Var = Var_new, Sin = sin(Var_new))

# Predict using the neural network from question (1)
pred_new <- predict(object = nn, newdata = newdata["Var"])

#+ a4_task3_plot, echo=FALSE, fig.width=6.4, fig.height=4, fig.cap="Neural network predictions within and outside the training interval."
plot(tr$Var, tr$Sin,
     cex = 2, col = "black",
     xlim = c(0, 50), ylim = range(c(newdata$Sin, pred_new)),
     xlab = "x", ylab = "sin(x)", main = "Neural network with logistic activation")

points(newdata$Var, newdata$Sin, col = "blue", cex = 1)
points(newdata$Var, pred_new, col = "red", cex = 1)

abline(v = 10, lty = 2, col = "gray40")

legend(x = "right",
       legend = c("Training", "Test", "Predicted"),
       col = c("black", "blue", "red"),
       pch = 1,
       bty = "n")
#'
#' The neural network provides relatively accurate predictions within the original interval $[0,10]$. However, outside this interval, the predictions deviate considerably from the true sine function, decreasing towards a seemingly constant value of approximately $-10.8$. While the true sine function continues to oscillate between $-1$ and $1$, the neural network even produces predictions outside this range. This illustrates the poor extrapolation ability of the trained neural network. Although the model successfully approximates the sine function within the original interval, it fails to capture its underlying periodic structure.
#'
#' ## Why predictions approach a constant
#'
#' TODO: Inspect the learned weights and explain the behavior.

#+ a4_task4, include=FALSE
# Add the analysis here.

#' ## Learning the inverse relationship
#'
#' TODO: Fit the inverse model and discuss its limitations.

#+ a4_task5, include=FALSE
# Add the analysis here.

