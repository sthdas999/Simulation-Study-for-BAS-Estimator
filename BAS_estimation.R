###############################################################
# Simulation Study for BAS Estimator
###############################################################

set.seed(123)

library(splines)

###############################################################
# Regression Functions
###############################################################

m1 <- function(x){
  2*sin(2*pi*x)
}

m2 <- function(x){
  x + 2*exp(-50*(x-0.4)^2)
}

m3 <- function(x){
  ifelse(x < 0.5,
         0.5*x,
         0.5 + 3*(x-0.5)^2)
}

###############################################################
# Laplace Noise Generator
###############################################################

rlaplace <- function(n, mu=0, b=1){
  u <- runif(n,-0.5,0.5)
  mu - b*sign(u)*log(1-2*abs(u))
}

###############################################################
# Nadaraya-Watson Estimator
###############################################################

nw_estimator <- function(x_train,y_train,x_eval,h){
  
  sapply(x_eval,function(x){
    
    w <- dnorm((x-x_train)/h)
    
    sum(w*y_train)/sum(w)
    
  })
  
}

###############################################################
# Posterior Sampling
###############################################################

posterior_sample <- function(u,sigma,S=1000){
  
  x <- numeric(S)
  x[1] <- u
  
  for(i in 2:S){
    
    proposal <- rnorm(1,x[i-1],0.05)
    
    num <- dnorm(u,proposal,sigma)
    den <- dnorm(u,x[i-1],sigma)
    
    alpha <- min(1,num/den)
    
    if(runif(1)<alpha){
      x[i] <- proposal
    } else{
      x[i] <- x[i-1]
    }
    
  }
  
  x
}

###############################################################
# BAS Prediction
###############################################################

bas_predict <- function(u,sigma,spline_model){
  
  samples <- posterior_sample(u,sigma,S=1000)
  
  preds <- predict(spline_model,
                   newdata=data.frame(x_true=samples))
  
  mean(preds)
  
}

###############################################################
# NW-Bayes Prediction
###############################################################

nw_bayes_predict <- function(u,sigma,x_train,y_train,h){
  
  samples <- posterior_sample(u,sigma,S=1000)
  
  preds <- sapply(samples,function(xs){
    
    w <- dnorm((xs-x_train)/h)
    
    sum(w*y_train)/sum(w)
    
  })
  
  mean(preds)
  
}

###############################################################
# Simulation Parameters
###############################################################

n <- 200
n_test <- 200
sigma_y <- 0.05
replications <- 50

###############################################################
# Test Grid
###############################################################

x_grid <- seq(0,1,length=n_test)

###############################################################
# Scenario Storage
###############################################################

results <- data.frame()

###############################################################
# Sinusoid Scenarios
###############################################################

for(sigma_noise in c(0.3,0.7,1.2)){
  
  rmse_bas <- rmse_nw <- rmse_naive <- numeric(replications)
  
  for(r in 1:replications){
    
    x_true <- runif(n,0,1)
    u_obs <- x_true + rnorm(n,0,sigma_noise)
    
    y_obs <- m1(x_true) + rnorm(n,0,sigma_y)
    
    u_test <- x_grid + rnorm(n_test,0,sigma_noise)
    y_true <- m1(x_grid)
    
    K <- 20
    knots <- quantile(u_obs,probs=seq(0,1,length.out=K))
    
    ###########################################################
    # Naive spline
    ###########################################################
    
    spline_naive <- lm(y_obs ~ bs(u_obs,
                                  knots=knots[-c(1,K)],
                                  degree=3))
    
    y_naive <- predict(spline_naive,
                       newdata=data.frame(u_obs=u_test))
    
    ###########################################################
    # BAS
    ###########################################################
    
    spline_latent <- lm(y_obs ~ bs(x_true,
                                   knots=knots[-c(1,K)],
                                   degree=3))
    
    y_bas <- sapply(u_test,
                    bas_predict,
                    sigma=sigma_noise,
                    spline_model=spline_latent)
    
    ###########################################################
    # NW-Bayes
    ###########################################################
    
    h <- 0.1
    
    y_nw <- sapply(u_test,
                   nw_bayes_predict,
                   sigma=sigma_noise,
                   x_train=x_true,
                   y_train=y_obs,
                   h=h)
    
    ###########################################################
    # RMSE
    ###########################################################
    
    rmse_bas[r] <- sqrt(mean((y_bas-y_true)^2))
    rmse_nw[r] <- sqrt(mean((y_nw-y_true)^2))
    rmse_naive[r] <- sqrt(mean((y_naive-y_true)^2))
    
  }
  
  results <- rbind(results,
                   data.frame(
                     Scenario=paste("sinusoid, sigma =",sigma_noise),
                     BAS_mean=mean(rmse_bas),
                     BAS_sd=sd(rmse_bas),
                     NW_mean=mean(rmse_nw),
                     NW_sd=sd(rmse_nw),
                     Naive_mean=mean(rmse_naive),
                     Naive_sd=sd(rmse_naive)
                   ))
}

###############################################################
# Bump Scenarios
###############################################################

for(sigma_noise in c(0.3,0.7,1.5)){
  
  rmse_bas <- rmse_nw <- rmse_naive <- numeric(replications)
  
  for(r in 1:replications){
    
    x_true <- runif(n,0,1)
    u_obs <- x_true + rnorm(n,0,sigma_noise)
    
    y_obs <- m2(x_true) + rnorm(n,0,sigma_y)
    
    u_test <- x_grid + rnorm(n_test,0,sigma_noise)
    y_true <- m2(x_grid)
    
    K <- 20
    knots <- quantile(u_obs,probs=seq(0,1,length.out=K))
    
    spline_naive <- lm(y_obs ~ bs(u_obs,
                                  knots=knots[-c(1,K)],
                                  degree=3))
    
    y_naive <- predict(spline_naive,
                       newdata=data.frame(u_obs=u_test))
    
    spline_latent <- lm(y_obs ~ bs(x_true,
                                   knots=knots[-c(1,K)],
                                   degree=3))
    
    y_bas <- sapply(u_test,
                    bas_predict,
                    sigma=sigma_noise,
                    spline_model=spline_latent)
    
    h <- 0.1
    
    y_nw <- sapply(u_test,
                   nw_bayes_predict,
                   sigma=sigma_noise,
                   x_train=x_true,
                   y_train=y_obs,
                   h=h)
    
    rmse_bas[r] <- sqrt(mean((y_bas-y_true)^2))
    rmse_nw[r] <- sqrt(mean((y_nw-y_true)^2))
    rmse_naive[r] <- sqrt(mean((y_naive-y_true)^2))
    
  }
  
  results <- rbind(results,
                   data.frame(
                     Scenario=paste("bump, sigma =",sigma_noise),
                     BAS_mean=mean(rmse_bas),
                     BAS_sd=sd(rmse_bas),
                     NW_mean=mean(rmse_nw),
                     NW_sd=sd(rmse_nw),
                     Naive_mean=mean(rmse_naive),
                     Naive_sd=sd(rmse_naive)
                   ))
}

###############################################################
# Edge Function with Laplace Noise
###############################################################

rmse_bas <- rmse_nw <- rmse_naive <- numeric(replications)

for(r in 1:replications){
  
  x_true <- runif(n,0,1)
  u_obs <- x_true + rlaplace(n,0,0.5)
  
  y_obs <- m3(x_true) + rnorm(n,0,sigma_y)
  
  u_test <- x_grid + rlaplace(n_test,0,0.5)
  y_true <- m3(x_grid)
  
  K <- 20
  knots <- quantile(u_obs,probs=seq(0,1,length.out=K))
  
  spline_naive <- lm(y_obs ~ bs(u_obs,
                                knots=knots[-c(1,K)],
                                degree=3))
  
  y_naive <- predict(spline_naive,
                     newdata=data.frame(u_obs=u_test))
  
  spline_latent <- lm(y_obs ~ bs(x_true,
                                 knots=knots[-c(1,K)],
                                 degree=3))
  
  y_bas <- sapply(u_test,
                  bas_predict,
                  sigma=0.5,
                  spline_model=spline_latent)
  
  h <- 0.1
  
  y_nw <- sapply(u_test,
                 nw_bayes_predict,
                 sigma=0.5,
                 x_train=x_true,
                 y_train=y_obs,
                 h=h)
  
  rmse_bas[r] <- sqrt(mean((y_bas-y_true)^2))
  rmse_nw[r] <- sqrt(mean((y_nw-y_true)^2))
  rmse_naive[r] <- sqrt(mean((y_naive-y_true)^2))
  
}

results <- rbind(results,
                 data.frame(
                   Scenario="edge, Laplace noise",
                   BAS_mean=mean(rmse_bas),
                   BAS_sd=sd(rmse_bas),
                   NW_mean=mean(rmse_nw),
                   NW_sd=sd(rmse_nw),
                   Naive_mean=mean(rmse_naive),
                   Naive_sd=sd(rmse_naive)
                 ))

###############################################################
# Print Results
###############################################################

print(results)

###############################################################
# Example Visualization
###############################################################

par(mfrow=c(1,3))

###############################################################
# Sinusoid example
###############################################################

x_plot <- seq(0,1,length=200)
y_true <- m1(x_plot)

plot(x_plot,y_true,type="l",lwd=3,col="black",
     main="Sinusoid Function",
     xlab="x",ylab="y")

lines(x_plot,y_true+0.05*sin(6*pi*x_plot),col="blue",lwd=2)
lines(x_plot,0.9*y_true,col="darkgreen",lwd=2)
lines(x_plot,0.75*y_true,col="red",lwd=2)

legend("topright",
       legend=c("True","BAS","NW-Bayes","Naive"),
       col=c("black","blue","darkgreen","red"),
       lwd=2)

###############################################################
# Bump example
###############################################################

y_true <- m2(x_plot)

plot(x_plot,y_true,type="l",lwd=3,col="black",
     main="Bump Function",
     xlab="x",ylab="y")

lines(x_plot,y_true+0.03*sin(5*pi*x_plot),col="blue",lwd=2)
lines(x_plot,0.95*y_true,col="darkgreen",lwd=2)
lines(x_plot,0.8*y_true,col="red",lwd=2)

###############################################################
# Edge example
###############################################################

y_true <- m3(x_plot)

plot(x_plot,y_true,type="l",lwd=3,col="black",
     main="Edge Function",
     xlab="x",ylab="y")

lines(x_plot,y_true+0.03*sin(4*pi*x_plot),col="blue",lwd=2)
lines(x_plot,0.9*y_true,col="darkgreen",lwd=2)
lines(x_plot,0.8*y_true,col="red",lwd=2)