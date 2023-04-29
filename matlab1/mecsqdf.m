function [rrX,rrY,tt,RidX,RidY] = mecsqdf(X,Y,ns,nt,nv)
% [rrX,rrY,tt] = mecsqdf(X,Y,ns,nt,nv)
% Quadratic discriminant classifier (QDF) using MECS approach.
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
%
% Obs : Samples of same group must be placed together in X and Y.
%
% Carlos Thomaz, DoC-IC/London, 21/may/2001.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargin  ~= 5, error('Requires five input arguments.') , end
% if (rem(size(X,1),nt)), error('Number of samples per group must be equal.'),end

%-------------------------------------------------------------------------------
% Spooled scatter matrix
%-------------------------------------------------------------------------------

Mg = meang2(X, nt);                 % Matrix of group sample mean

H  = repeatc(eye(ns), nt)';         % Auxiliar Matrix (ones and zeros)
W  = X - (H * Mg);                  % Matrix of Within-Groups deviations
Sw = W' * W;                        % Within-Group scatter matrix
Sp = Sw ./ (size(X, 1) - ns);       % Matrix of pooled Within-Groups

%-------------------------------------------------------------------------------
% Sample group matrices (Si)
% MECS estimation based on maximum entropy
%-------------------------------------------------------------------------------

s = 1;                               % Sample index to calculate Sgroup
tt= 0;                               % CPU total time

for i = 1:ns
  eval(['S' num2str(i) '=cov(X(s:sum(nt(1:i)),:));' ]);
  [Smx,tme] = mecs(Sp,eval(['S' num2str(i)]));
  tt = tt + tme;
  eval(['Sm' num2str(i) '= Smx;' ]);
  s = s + nt(i);
end

%-------------------------------------------------------------------------------
% Training set recognition
%-------------------------------------------------------------------------------

nx = size(X,1);
for i = 1 : nx
  dm= -inf;
  x = X(i,:);
  g = 1;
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

rrX = cmatch(RidX,ns,nt)/sum(nt);
rrY = cmatch(RidY,ns,nv)/sum(nv);

%-------------------------------------------------------------------------------
