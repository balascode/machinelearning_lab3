
#' # Assignment 2. Kernel methods
#'
#' ## Data preparation

#+ a2_data_preparation, include=FALSE

library(geosphere)

set.seed(1234567890)

# Load the datasets
stations <- read.csv(
  "data/stations.csv",
  fileEncoding = "latin1"
)

temps <- read.csv("data/temps50k.csv")

# Inspect the datasets
dim(stations)
dim(temps)

head(stations)
head(temps)

str(stations)
str(temps)

# Check for missing values
sum(is.na(stations))
sum(is.na(temps))

# Merge the datasets using the station number
st <- merge(
  stations,
  temps,
  by = "station_number"
)

# Inspect the merged dataset
dim(st)
head(st)
names(st)

# Convert the measurement dates
st$date <- as.Date(st$date)

# Create a combined date and time variable
st$datetime <- as.POSIXct(
  paste(st$date, st$time),
  format = "%Y-%m-%d %H:%M:%S",
  tz = "UTC"
)

# Check the available measurement period
range(st$date)

# Check the temperature range
range(st$air_temperature)

# Check for missing values after conversion
sum(is.na(st))

#'
#'
#' The weather station and temperature datasets were merged
#' using station_number to obtain the geographical information
#' for each temperature measurement. The resulting dataset
#' contained 50,000 observations with no missing values.
#'


#' ## Forecast setup

#+ a2_forecast_setup, include=FALSE

# Select the forecast location
target_latitude <- 58.4274
target_longitude <- 14.826

# Select the forecast date
forecast_date <- as.Date("2013-11-04")

# Create prediction times from 04:00 to 24:00
forecast_hours <- seq(4, 24, by = 2)

forecast_times <- as.POSIXct(
  paste(forecast_date, "00:00:00"),
  tz = "UTC"
) + forecast_hours * 3600

# Display the forecast times
print(forecast_times)

# Check the number of predictions
length(forecast_times)

# Check observations available before the first prediction
sum(st$datetime < forecast_times[1])

#'
#' We selected the location at latitude 58.4274 and longitude
#' 14.826 and made a temperature forecast for 4 November 2013.
#' The temperatures were predicted at two-hour intervals
#' from 04:00 to midnight. For each prediction, only measurements
#' recorded before the corresponding date and time were used.
#'


#' ## Gaussian kernels and bandwidth selection

#+ a2_kernel_setup, include=FALSE

# Select the kernel widths
h_distance <- 100
h_date <- 30
h_time <- 3

# Define the Gaussian kernel function
gaussian_kernel <- function(d, h) {
  exp(-0.5 * (d / h)^2)
}

# Calculate geographical distances in kilometres
st$distance_km <- distHaversine(
  cbind(st$longitude, st$latitude),
  c(target_longitude, target_latitude)
) / 1000

# Extract the measurement time in decimal hours
st$hour <- as.numeric(format(st$datetime, "%H", tz = "UTC")) +
  as.numeric(format(st$datetime, "%M", tz = "UTC")) / 60 +
  as.numeric(format(st$datetime, "%S", tz = "UTC")) / 3600

# Inspect the geographical distances
summary(st$distance_km)

# Check the measurement hours
range(st$hour)

# Check the Gaussian kernel values
gaussian_kernel(
  c(0, 100, 200, 300),
  h_distance
)

# Calculate geographical kernel weights
st$k_distance <- gaussian_kernel(
  st$distance_km,
  h_distance
)

summary(st$k_distance)

#'
#' The Gaussian kernel is defined as
#'
#' $$K(d,h)=\exp\left(-\frac{d^2}{2h^2}\right),$$
#'
#' where $d$ is the distance and $h$ is the kernel width.
#'

#' ### Kernel width plots

#+ a2_kernel_plots, echo=FALSE, fig.width=8, fig.height=3.5, fig.cap="Gaussian kernel weights for geographical distance, date difference and time difference."

# Create distance sequences for plotting
distance_values <- seq(0, 400, length.out = 200)
date_values <- seq(0, 120, length.out = 200)
time_values <- seq(0, 12, length.out = 200)

# Save the original plotting settings
old_par <- par(no.readonly = TRUE)

# Display the three plots together
par(mfrow = c(1, 3), mar = c(4, 4, 3, 1))

# Geographical kernel
plot(
  distance_values,
  gaussian_kernel(distance_values, h_distance),
  type = "l",
  col = "steelblue",
  lwd = 2,
  ylim = c(0, 1),
  xlab = "Distance (km)",
  ylab = "Kernel weight",
  main = "Geographical kernel"
)

abline(v = h_distance, lty = 2, col = "gray")

# Date kernel
plot(
  date_values,
  gaussian_kernel(date_values, h_date),
  type = "l",
  col = "steelblue",
  lwd = 2,
  ylim = c(0, 1),
  xlab = "Difference (days)",
  ylab = "Kernel weight",
  main = "Date kernel"
)

abline(v = h_date, lty = 2, col = "gray")

# Time kernel
plot(
  time_values,
  gaussian_kernel(time_values, h_time),
  type = "l",
  col = "steelblue",
  lwd = 2,
  ylim = c(0, 1),
  xlab = "Difference (hours)",
  ylab = "Kernel weight",
  main = "Time kernel"
)

abline(v = h_time, lty = 2, col = "gray")

# Restore plotting settings
par(old_par)

#'
#' We chose kernel widths of 100 km, 30 days and 3 hours
#' for geographical distance, date difference and time
#' difference, respectively.
#'
#' As shown in the plots, the weights are close to one
#' for small distances and gradually approach zero as
#' the distances increase. These widths were chosen
#' manually to give greater importance to nearby stations,
#' recent measurements and similar times of the day,
#' without using cross-validation.
#'


#' ## Temperature prediction
#'
#' The temperature forecast was calculated in two ways.
#' First, the three kernel weights were added, and then
#' the same calculation was repeated using their product.
#'
#' $$w_i^{sum}=K_{distance,i}+K_{date,i}+K_{time,i}$$
#'
#' $$w_i^{product}=K_{distance,i}K_{date,i}K_{time,i}$$
#'
#' For both methods, the predicted temperature was obtained
#' by taking a weighted average of the historical measurements:
#'
#' $$\hat{T}=\frac{\sum_{i=1}^{n}w_iT_i}
#' {\sum_{i=1}^{n}w_i}.$$
#'
#' The date difference was measured in calendar days.
#' For the time difference, we used a 24-hour cycle so
#' that, for example, 23:00 and 01:00 were treated as
#' two hours apart rather than 22 hours.
#'

#+ a2_temperature_prediction, include=FALSE

# Initialize vectors for the predicted temperatures
temp_sum <- numeric(length(forecast_times))
temp_product <- numeric(length(forecast_times))
n_available <- integer(length(forecast_times))

# Calculate predictions for each forecast time
for (i in seq_along(forecast_times)) {
  
  current_time <- forecast_times[i]
  
  # Use only measurements taken before the forecast time
  historical <- st[st$datetime < current_time, ]
  
  n_available[i] <- nrow(historical)
  
  # Calculate the difference in calendar days
  current_date <- as.Date(current_time, tz = "UTC")
  
  date_difference <- abs(
    as.numeric(current_date - historical$date)
  )
  
  # Calculate the circular time-of-day difference
  target_hour <- forecast_hours[i] %% 24
  
  hour_difference <- abs(
    historical$hour - target_hour
  )
  
  hour_difference <- pmin(
    hour_difference,
    24 - hour_difference
  )
  
  # Calculate the three kernel weights
  k_distance <- historical$k_distance
  
  k_date <- gaussian_kernel(
    date_difference,
    h_date
  )
  
  k_time <- gaussian_kernel(
    hour_difference,
    h_time
  )
  
  # Combine the kernels by addition
  weights_sum <- k_distance + k_date + k_time
  
  # Combine the kernels by multiplication
  weights_product <- k_distance * k_date * k_time
  
  # Check that both weight sums are positive
  stopifnot(
    sum(weights_sum) > 0,
    sum(weights_product) > 0
  )
  
  # Predict temperature using the sum of kernels
  temp_sum[i] <- weighted.mean(
    historical$air_temperature,
    weights_sum
  )
  
  # Predict temperature using the product of kernels
  temp_product[i] <- weighted.mean(
    historical$air_temperature,
    weights_product
  )
}

# Store the prediction results
forecast_results <- data.frame(
  Time = sprintf("%02d:00", forecast_hours),
  Observations = n_available,
  Sum = temp_sum,
  Product = temp_product
)

# Display the results
print(forecast_results)

# Check that all predictions are valid
stopifnot(
  all(is.finite(temp_sum)),
  all(is.finite(temp_product))
)


#' ## Comparison of temperature forecasts

#+ a2_forecast_plot, echo=FALSE, fig.width=7, fig.height=4.5, fig.cap="Temperature forecasts using the sum and product of Gaussian kernels."

# Determine the temperature range for both forecasts
temperature_range <- range(c(temp_sum, temp_product))

# Plot the sum-based forecast
plot(
  forecast_hours,
  temp_sum,
  type = "o",
  pch = 19,
  col = "steelblue",
  lwd = 2,
  xaxt = "n",
  ylim = c(
    temperature_range[1] - 0.5,
    temperature_range[2] + 1.5
  ),
  xlab = "Time of day",
  ylab = "Predicted temperature (°C)",
  main = "Temperature forecast - 4 November 2013"
)

# Add the time labels
axis(
  1,
  at = forecast_hours,
  labels = sprintf("%02d:00", forecast_hours),
  cex.axis = 0.8
)

# Add the product-based forecast
lines(
  forecast_hours,
  temp_product,
  type = "o",
  pch = 17,
  col = "firebrick",
  lwd = 2
)

# Add the legend
legend(
  "topright",
  legend = c("Sum of kernels", "Product of kernels"),
  col = c("steelblue", "firebrick"),
  lty = 1,
  pch = c(19, 17),
  lwd = 2,
  bty = "n"
)


#'
#' Both forecasts show an increase in temperature towards
#' midday and a gradual decrease afterwards. The highest
#' predicted temperature is 6.21°C at 14:00 when using
#' the sum of kernels and 10.10°C at 12:00 when using
#' their product.
#'
#' The product gives higher temperature predictions throughout
#' the day, with a more noticeable difference between daytime
#' and nighttime temperatures.
#'
#' With the sum, a measurement from a distant station or
#' an older date can still receive a relatively large weight
#' if it is close in another dimension. In contrast, with
#' the product, a small value in any of the three kernels
#' reduces the overall weight.
#'
#' This explains why the sum gives a smoother forecast,
#' while the product is more influenced by local and recent
#' weather conditions at similar times of the day. However,
#' without comparing the predictions with actual temperatures,
#' it is difficult to determine which method is more accurate.
#'

