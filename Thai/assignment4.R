#' # Assignment 4. Neural networks
#'
#' ## Learning the sine function
#'
#' A neural network is trained to approximate the sine function. A total of 500 observations are generated from a uniform distribution on the interval $[0,10]$, where the response variable is obtained by applying the sine function to each observation. The first 25 observations are used for training and the remaining 475 for testing.
#'
#' The neural network consists of one hidden layer with 10 hidden units, logistic activation functions and a linear output layer.

#+ a4_task1, include=FALSE
#### Task 1 ####
### Data preparation and parameter initialization ###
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

### Train the neural network using the training data ###
nn <- neuralnet(formula = Sin ~ Var, data = tr, hidden = 10, 
                startweights = winit, act.fct = "logistic", linear.output = TRUE)
pred <- predict(object = nn, newdata = te["Var"])  

#+ a4_task1_plot, echo = FALSE, out.width = "50%", fig.cap="Training data, test data and neural network predictions using logistic activation."
### Plot the training observations ###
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
legend(x = "bottomright", legend = c("Training", "Test", "Predicted"),
       col = c("black", "blue", "red"), pch = 1, bty = "n")

#' The predicted values closely follow the observed test values across most of the interval $[0,10]$, indicating that the neural network successfully approximates the sine function despite being trained on only 25 observations. The largest deviations occur approximately between $x=5$ and $x=6.8$, where the model tends to underestimate the true values. This may be explained by the limited number of training observations in this region. Overall, the model demonstrates good predictive performance within the considered interval.
#'
#' ## Activation functions
#'
#' The analysis in question 1 is repeated using three different activation functions: linear, ReLU and softplus. The same training and test sets, network architecture and initial weights are used to investigate how the choice of activation function affects the predictive performance.
#'
#' The three activation functions are defined as $$h_1(x)=x,\qquad h_2(x)=\max\{0,x\},\qquad h_3(x)=\ln(1+\exp(x)).$$

#+ a4_task2, include=FALSE
#### Task 2 ####
### Define the custom activation functions ###
linear <- function(x) x
softplus <- function(x) log(1 + exp(x))

# neuralnet::neuralnet uses act.deriv.fct <- Deriv::Deriv(act.fct). 
# Deriv::Deriv(\(x) pmax(0, x)) gives an error. 
# The symbolic differentiation rule is not predefined for pmax()
relu <- function(x) (x + abs(x)) / 2

### Train the neural network with different activation functions ###
# With linear activation
nn_linear <- neuralnet(formula = Sin ~ Var, data = tr, hidden = 10,
                       startweights = winit, act.fct = linear, linear.output = TRUE)

# With ReLU activation
nn_relu <- neuralnet(formula = Sin ~ Var, data = tr, hidden = 10,
                     startweights = winit, act.fct = relu, linear.output = TRUE)

# With softplus activation
nn_softplus <- neuralnet(formula = Sin ~ Var, data = tr, hidden = 10,
                         startweights = winit, act.fct = softplus, linear.output = TRUE)

### Predict the sine values for the test observations ###
pred_linear <- predict(object = nn_linear, newdata = te["Var"])
pred_relu <- predict(object = nn_relu, newdata = te["Var"])
pred_softplus <- predict(object = nn_softplus, newdata = te["Var"])

#+ a4_task2_plot, echo=FALSE,fig.cap="Comparison of neural network predictions using logistic, linear, ReLU and softplus activation functions."
### Plot the predictions with different activation functions ###
# A common plotting function to avoid repeating the same code
plot_nn <- function(predictions, title) {
  plot(tr$Var, tr$Sin,
       cex = 2, col = "black",
       xlim = c(0, 10), ylim = common_ylim,
       xlab = "x", ylab = "sin(x)",
       main = title)
  
  points(te$Var, te$Sin, col = "blue", cex = 1)
  points(te$Var, predictions, col = "red", cex = 1)
  
  legend(x = "bottomright",legend = c("Training", "Test", "Predicted"),
         col = c("black", "blue", "red"), pch = 1, bty = "n", cex = 0.7)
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
#' To investigate the extrapolation ability of the neural network trained in question 1, 500 new observations are sampled uniformly from the interval $[0,50]$. The sine function is applied to each observation, and predictions are obtained using the previously trained neural network without updating its weights and biases.

#+ a4_task3, include=FALSE
#### Task 3 ####
### Data preparation ###
set.seed(12345)
Var_new <- runif(500, 0, 50)
newdata <- data.frame(Var = Var_new, Sin = sin(Var_new))

### Predict using the neural network from question (1) ###
pred_new <- predict(object = nn, newdata = newdata["Var"])

#+ a4_task3_plot, echo=FALSE, fig.width=6.4, fig.height=4, fig.cap="Neural network predictions within and outside the training interval."
### Plot the training data, new test data and predictions from the neural network trained in question (1) ###
plot(tr$Var, tr$Sin,
     cex = 2, col = "black",
     xlim = c(0, 50), ylim = range(c(newdata$Sin, pred_new)),
     xlab = "x", ylab = "sin(x)", main = "Neural network with logistic activation")

points(newdata$Var, newdata$Sin, col = "blue", cex = 1)
points(newdata$Var, pred_new, col = "red", cex = 1)

abline(v = 10, lty = 2, col = "gray40")

legend(x = "right", legend = c("Training", "Test", "Predicted"),
       col = c("black", "blue", "red"), pch = 1, bty = "n")
#'
#' The neural network provides relatively accurate predictions within the original interval $[0,10]$. However, outside this interval, the predictions deviate considerably from the true sine function, decreasing towards a seemingly constant value of approximately $-10.8$. While the true sine function continues to oscillate between $-1$ and $1$, the neural network even produces predictions outside this range. This illustrates the poor extrapolation ability of the trained neural network. Although the model successfully approximates the sine function within the original interval, it fails to capture its underlying periodic structure.
#'
#' ## Explaining the convergence of predictions
#'
#' The convergence observed in question 3 can be explained by the saturation property of the logistic activation function used in the hidden layer of the neural network. Following Lindholm et al. (2026, Section 6.1), the logistic activation function is defined as
#'
#' $$h(z)=\frac{1}{1+e^{-z}}.$$
#'
#' As $z$ approaches positive or negative infinity, the activation function saturates at 1 or 0, respectively:
#' $$\begin{aligned}
#' \lim_{z\to+\infty}h(z)&=\frac{1}{1+0}=1,\\[6pt]
#' \lim_{z\to-\infty}h(z)&=0.
#' \end{aligned}$$
#'
#' In our neural network, which consists of one input feature ($p=1$) and ten hidden units ($U=10$), Equation (6.4) in Lindholm et al. (2026) reduces to $$q_k=h(W_{k1}x_1+b_k)=\frac{1}{1+e^{-(W_{k1}x_1+b_k)}},\qquad k=1,\ldots,10.$$
#' Consequently, as $x_1\to+\infty$, the limiting output of each hidden unit depends on its estimated weight $W_{k1}$ and, in the case of a zero weight, its bias $b_k$. To determine the limiting prediction of the neural network, we therefore investigate its estimated weights and biases.

#' The estimated weights and biases are extracted from `nn$weights`. According to the implementation of `predict.nn()` in the `neuralnet` package, the estimated parameters are stored as a nested list indexed by training repetition and layer. Each weight matrix contains the biases in its first row and the remaining connection weights in subsequent rows, with each column corresponding to a neuron in the receiving layer.
#' 
#'
#' Following the notation in Equation (6.6a) of Lindholm et al. (2026), the output of hidden unit $k$ in our neural network is given by
#'
#' $$q_k=h(W_{k1}^{(1)}x_1+b_k^{(1)}),\qquad k=1,\ldots,10.$$
#'
#' Since the estimated weights and biases are fixed after training, the limiting output of each hidden unit as $x_1\to+\infty$ is determined by the sign of its input weight, or by its bias if the weight is zero:
#'
#' $$\lim_{x_1\to+\infty}q_k=\begin{cases}
#' 1, & W_{k1}^{(1)}>0,\\
#' 0, & W_{k1}^{(1)}<0,\\
#' h(b_k^{(1)}), & W_{k1}^{(1)}=0.
#' \end{cases}$$
#'
#' By examining the estimated weights of the first layer, we find that hidden units 1, 3 and 6 have positive input weights, while the remaining hidden units have negative input weights. Consequently, the outputs of these three hidden units converge to 1, whereas the remaining outputs converge to 0.
#'
#' Since the output layer is linear, the limiting prediction can be calculated using Equation (6.6b) of Lindholm et al. (2026):
#'
#' $$\begin{aligned}
#' \lim_{x_1\to+\infty}\hat{y}
#' &=\sum_{k=1}^{10}W_k^{(2)}\lim_{x_1\to+\infty}q_k+b^{(2)}\\
#' &=W_1^{(2)}+W_3^{(2)}+W_6^{(2)}+b^{(2)}\\
#' &\approx-11.0825.
#' \end{aligned}$$
#'
#' This explains why the predictions in question 3 gradually approach a constant value rather than continuing to oscillate like the true sine function. The predictions have not yet reached the theoretical limit at $x_1=50$, since some hidden units have not fully saturated.
#+ a4_task4, comment = NA
# Extract weights and biases from the first layer
W1 <- nn$weights[[1]][[1]][2,] # Second row = Weight
b1 <- nn$weights[[1]][[1]][1,] # First row = Bias

# Extract weights and bias from the second layer
W2 <- nn$weights[[1]][[2]][-1,1] # All other rows except first row = Weight
b2 <- nn$weights[[1]][[2]][1,1] # First row = Bias

# Calculate the limiting outputs of the hidden units
q_limit <- ifelse(W1 > 0, 1,
                  ifelse(W1 < 0, 0, 1 / (1 + exp(-b1))))

# Calculate the limiting prediction
pred_limit <- sum(W2 * q_limit) + b2

cat("As the input approaches infinity, the outputs of the hidden units approach (",
    paste(q_limit, collapse = ", "), ").\n", sep = "")
cat("As the input approaches infinity, the output of the output layer approach", 
    paste0(pred_limit, "."))
#'
#' 
#' ## Predicting x from sin(x)
#'
#' In contrast to the previous questions, the roles of the input and response variables are reversed. A total of 500 observations are sampled uniformly from the interval $[0,10]$, where $\sin(x)$ is used as the input feature and $x$ is the response variable. All 500 observations are used for both training and prediction.

#+ a4_task5, include=FALSE
#### Task 5 ####
set.seed(12345)
Var_inverse <- runif(500, 0, 10)
inverse_data <- data.frame(Var = Var_inverse, Sin = sin(Var_inverse))

### Train the neural network ###
nn_inverse <- neuralnet(formula = Var ~ Sin, data = inverse_data,
                        hidden = 10, startweights = winit,
                        act.fct = "logistic",linear.output = TRUE, threshold = 0.1)

### Predict on the training data ###
pred_inverse <- predict(object = nn_inverse, newdata = inverse_data["Sin"])
#'

#+ a4_task5_plot, echo=FALSE, fig.width=6.4, fig.height=4, fig.pos = "h",fig.cap="Neural network predictions of x from sin(x)."
### Plot the training data and the corresponding predictions ###
plot(inverse_data$Sin, inverse_data$Var,
     cex = 1, col = "black", xlim = c(-1, 1),
     ylim = range(c(inverse_data$Var, pred_inverse)),
     xlab = "sin(x)", ylab = "x", main = "Predicting x from sin(x)")

points(inverse_data$Sin, pred_inverse, col = "red", cex = 1)

legend(x = "topleft", legend = c("Training", "Predicted"),
       col = c("black", "red"), pch = 1, bty = "n", cex = 1)
#' The neural network performs poorly even though all 500 observations are used for both training and prediction. This can be explained by the fact that the sine function is not one-to-one over the interval $[0,10]$. Multiple values of $x$ can produce the same value of $\sin(x)$, whereas the neural network can only return a single prediction for a given input.
#'
#' Since the neural network minimizes the sum of squared errors (err.fct = "sse" as default), it attempts to find a compromise between the possible response values. This explains why many of the predicted values lie between the different branches of the true relationship rather than closely following the observed values. The poor predictive performance is therefore primarily explained by the ambiguity of the inverse relationship, rather than a lack of training data.
#' 
#' # Statement of Contribution
#' Thai was responsible for the third theoretical question and Assignment 4 (Neural Networks). Hampus was responsible for the second theoretical question and Assignment 3 (Support Vector Machines), while Balaji was responsible for the first theoretical question and Assignment 2 (Kernel Methods). All group members subsequently discussed their respective solutions, reviewed each other's code, and explained their approaches to ensure a shared understanding of the material. The final report was jointly reviewed before the seminar.