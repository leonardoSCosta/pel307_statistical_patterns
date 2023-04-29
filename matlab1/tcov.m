function [St,tt] = tcov(X)
% [St,tt] = tcov(X)
% Toeplitz covariance estimator for a sample data X.
% The matrix X must contain only observations associated to one group.
%
% Output
% St - The Toeplitz covariance approximation of a sample data X.
% tt - CPU total time in seconds of Toeplitz calculation.
%
% Input 
% X - Sample data where each row is an observation and each column a variable.
%
% Reference:
% K. Fukunaga, Statistical Pattern Recognition
% Second edition, pp. 160-169, 1990.
%
% Carlos Thomaz, DoC-IC/London, 29-jul-2002.

%-------------------------------------------------------------------------------
% Toeplitz approximation
%-------------------------------------------------------------------------------

p = size(X,2);                            % Number of variables (dimension)
S = cov(X);                               % Covariance matrix of X
t0= cputime;                              % CPU time of Toeplitz

D = diag(sqrt(diag(S)));                  % Diagonal standard deviations of X
R = corrcoef(X);                          % Correlation matrix of X

ro = mean(diag(R,1));                     % The ro estimate
ROp(1:p) = 0;                             % The RO p-vector
for i = 1:p, ROp(i) = ro ^ (i-1); end

Rt = toeplitz(ROp);                       % Toeplitz form
St = D * Rt * D;                          % Toeplitz covariance approximation

tt = cputime - t0;                        % CPU total time of Toeplitz

%-------------------------------------------------------------------------------
