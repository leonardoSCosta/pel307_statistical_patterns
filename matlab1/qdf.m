function [rrX,rrY,tt] = qdf(X,Y,ns,nt,nv)
% [rrX,rrY,tt] = qdf(X,Y,ns,nt,nv)
% Quadratic discriminant classifier (QDF).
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
%       Also, nt and nv must be equal for all groups.
%
% Carlos Thomaz, DoC-IC/London, 21/sep/2001.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargin  ~= 5, error('Requires five input arguments.') , end

if (rem(size(X,1),nt)), error('Number of samples per group must be equal.'),end
if ((size(X,1)/ns)<=size(X,2)), rrX=0.00; rrY=0.00; return; end

%-------------------------------------------------------------------------------
% Sample mean and sample group covariance matrices
%-------------------------------------------------------------------------------

Mg = meang2(X,nt);                    % Matrix of group sample means
s  = 1;                              % Sample index to calculate Sgroup
tt = 0;                              % CPU total time

for i = 1:ns
  t0 = cputime;
  eval(['S' num2str(i) '=cov(X(s:nt*i,:));' ]);
  tt = tt + (cputime-t0);
  s = s + nt;
end

%-------------------------------------------------------------------------------
% Training set recognition
%-------------------------------------------------------------------------------

g  = 0;
nx = size(X,1);

for i = 1 : nx
    dm= -inf;
    x = X(i,:);
    for j = 1 : ns
        m = Mg(j,:);
        S = eval(['S' num2str(j)]);
        d = -(1/2)*log(det(S)) - (1/2)*(x-m)*(inv(S))*((x-m)');
        if (d > dm),dm = d;g = j;end
    end
    RidX(i,:) = g;
end

%-------------------------------------------------------------------------------
% Test set recognition
%-------------------------------------------------------------------------------

ny = size(Y,1);

for i = 1 : ny
    dm= -inf;
    y = Y(i,:);
    for j = 1 : ns
        m = Mg(j,:);
        S = eval(['S' num2str(j)]);
        d = -(1/2)*log(det(S)) - (1/2)*(y-m)*(inv(S))*((y-m)');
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
