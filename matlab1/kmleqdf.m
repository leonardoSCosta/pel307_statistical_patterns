function [rrX,rrY,tt] = kmleqdf(X,Y,ns,nt,nv,k)
% [rrX,rrY,tt] = kmleqdf(X,Y,ns,nt,nv,k)
% Quadratic discriminant classifier (QDF) using Omachi KMLE approach.
%
% Output
% rrX - Recognition rate of training samples.
% rrY - Recognition rate of test samples.
% tt  - CPU total time in seconds of covariance matrices calculation.
%
% Input
% X   - Matrix of training set, whose rows represent training samples.
% Y   - Matrix of test set, whose rows represent test samples.
% ns  - Number of classes (or groups).
% nt  - Number of training samples of each class.
% nv  - Number of test samples of each class.
% k   - Number of eigenvalues to preserve (see kmle.m for details).
%
% Obs : Samples of same group must be placed together in X and Y.
%       Also, nt and nv must be equal for all groups.
%
% Carlos Thomaz, DoC-IC/London, 04/oct/2001.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargin  ~= 6, error('Requires six input arguments.'), end
if (rem(size(X,1),nt)), error('Number of samples per group must be equal.'),end

%-------------------------------------------------------------------------------
% Sample mean, group matrices (Si) and KMLE approximation
%-------------------------------------------------------------------------------

Mg= meang2(X,nt);                     % Matrix of group sample mean
s = 1;                               % Sample index to calculate Sgroup
tt= 0;                               % CPU total time

for i = 1:ns
  eval(['S' num2str(i) '=cov(X(s:nt*i,:));' ]);
  [Smx,tkm] = kmle(eval(['S' num2str(i)]),k);
  tt = tt + tkm;
  eval(['Sm' num2str(i) '= Smx;' ]);
  s = s + nt;
end

%-------------------------------------------------------------------------------
% Training set recognition
%-------------------------------------------------------------------------------

nx = size(X,1);
for i = 1 : nx
  dm= -inf;
  x = X(i,:);
  for j = 1 : ns
    m  = Mg(j,:);
    Smx= eval(['Sm' num2str(j)]);
    d  = -(1/2)*log(det(Smx)) - (1/2)*(x-m)*(inv(Smx))*((x-m)');
    if (d > dm),dm = d;g = j;end
  end
  RidX(i,:) = g;
end

%-------------------------------------------------------------------------------
% Testing set recognition
%-------------------------------------------------------------------------------

ny = size(Y,1);
for i = 1 : ny
  dm= -inf;
  y = Y(i,:);
  for j = 1 : ns
    m  = Mg(j,:);
    Smx= eval(['Sm' num2str(j)]);
    d  = -(1/2)*log(det(Smx)) - (1/2)*(y-m)*(inv(Smx))*((y-m)');
    if (d > dm),dm = d;g = j;end
  end
  RidY(i,:) = g;
end

%-------------------------------------------------------------------------------
% Calculates the recognition rate
%-------------------------------------------------------------------------------

rrX = cmatch(RidX,ns,nt)/(ns*nt);
rrY = cmatch(RidY,ns,nv)/(ns*nv);

%-------------------------------------------------------------------------------
