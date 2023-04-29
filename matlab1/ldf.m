function [rrX, rrY, tt, RidX, RidY] = ldf(X, Y, ns, nt, nv)
% [rrX,rrY,tt] = ldf(X,Y,ns,nt,nv)
% Linear Discriminant Function (LDF), that is, QDF+Spooled
%
% Output
% rrX - Recognition rate of the training samples.
% rrY - Recognition rate of the test samples.
% tt  - CPU total time in seconds of covariance matrix calculation.
%
% Input
% X    - Matrix of training set, whose each row represents a training sample.
% Y    - Matrix of testing set, whose each row represents a testing sample.
% ns   - Number of distinct subjects (groups) readen.
% nt   - Number of photos of each subject used as training face.
% nv   - Number of test samples of each class.
%
% Obs : Samples of same group must be placed together in X.
%
% Reference : R.A.Johnson, Applied Multivariate Statistical Analysis.
% Carlos Thomaz, DoC-IC/London, 19/jul/2001.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargin  ~= 5, error('Requires five input arguments.') , end

%-------------------------------------------------------------------------------
% Spooled scatter matrix
%-------------------------------------------------------------------------------

t0=cputime;

Mg = meang2(X, nt);           % Matrix of group sample mean
H  = repeatc(eye(ns), nt)';   % Auxiliar Matrix (ones and zeros)
W  = X - (H * Mg);            % Matrix of Within-Groups deviations
Sw = W' * W;                  % Within-Group scatter matrix
Sp = Sw ./ (size(X, 1) - ns); % Matrix of pooled Within-Groups

tt = cputime - t0;

%-------------------------------------------------------------------------------
% Training set recognition
%-------------------------------------------------------------------------------
g = 1;
nx = size(X, 1);
for i = 1 : nx
  dm= -inf;
  x = X(i, :);
  for j = 1 : ns
    m  = Mg(j, :);
    d  = - 0.5 * log(det(Sp)) - 0.5 * (x - m) * (inv(Sp)) * ((x - m)');
    if (d > dm),dm = d;g = j;end
  end
  RidX(i, :) = g;
end

%-------------------------------------------------------------------------------
% Testing set recognition
%-------------------------------------------------------------------------------

ny = size(Y, 1);
for i = 1 : ny
  dm= -inf;
  y = Y(i, :);
  for j = 1 : ns
    m  = Mg(j, :);
    d  = - 0.5 * log(det(Sp)) - 0.5 * (y - m) * (inv(Sp)) * ((y - m)');
    if (d > dm),dm = d;g = j;end
  end
  RidY(i, :) = g;
end

%-------------------------------------------------------------------------------
% Calculates the recognition rate
%-------------------------------------------------------------------------------

rrX = cmatch(RidX, ns, nt) / sum(nt);
rrY = cmatch(RidY, ns, nv) / sum(nv);

%-------------------------------------------------------------------------------
