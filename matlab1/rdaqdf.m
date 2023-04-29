function [rrX,rrY,Vw,tt] = rdaqdf(X,Y,ns,nt,nv)
% [rrX,rrY,Vw,tt] = rdaqdf(X,Y,ns,nt,nv)
% Quadratic discriminant classifier (QDF) using Friedman RDA approach.
%
% Output
% rrX - Recognition rate of training samples.
% rrY - Recognition rate of test samples.
% Vw  - The RDA mixing parameters lambda and gamma of all groups.
% tt  - CPU total time in seconds of covariance matrices calculation.
%
% Input
% X   - Matrix of training set, whose rows represent training samples.
% Y   - Matrix of test set, whose rows represent test samples.
% ns  - Number of classes (or groups).
% nt  - Number of training samples of each class.
% nv  - Number of test samples of each class.
%
% Obs : Samples of same group must be placed together in X.
%
% Carlos Thomaz, DoC-IC/London, 13/jul/2001.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargin  ~= 5, error('Requires five input arguments.') , end

%-------------------------------------------------------------------------------
% Calculation of mean group (Mg), group (Sk) and within-group (S) matrices
%-------------------------------------------------------------------------------

Mg= meang2(X,nt);                     % Matrix of group sample mean
W = zeros(size(X,2));                % Sample within groups matrix
s = 1;                               % Sample index to calculate Sgroup

for i = 1:ns
  eval(['S' num2str(i) '= (nt(i)-1)*cov(X(s:sum(nt(1:i)),:));' ]);
  W = W + eval(['S' num2str(i)]);
  s = s + nt(i);
end

Sp= W;                               % Within-group covariance matrix

%-------------------------------------------------------------------------------
% Smx RDA optimization and construction
%-------------------------------------------------------------------------------

[lba,gma,tt] = rda(X,ns,nt);
Vw= [lba,gma];

p = size(X,2);
I = eye(p);

for i = 1:ns
    Wl= (1 - lba) * nt(i) + lba * sum(nt);
    t0 = cputime;
    Sl = (1-lba)*eval(['S' num2str(i)]) + lba*Sp;
    Smx= (1-gma)*Sl/Wl + (gma/p)*trace(Sl/Wl)*I;
    tt = tt + (cputime-t0);
    eval(['Sm' num2str(i) '= Smx;' ]);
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

rrX = cmatch(RidX,ns,nt)/sum(nt);
rrY = cmatch(RidY,ns,nv)/sum(nv);

%-------------------------------------------------------------------------------
