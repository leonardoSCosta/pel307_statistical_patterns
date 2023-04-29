function [rrX,rrY,alp,tt] = vnesspzw(X,Y,ns,nt,nv,h)
% [rrX,rrY,tt] = vnesspzw(X,Y,ns,nt,nv,h)
% Parzen Window classifier (PZW) using Van Ness approach.
%
% Output
% rrX - Recognition rate of training samples.
% rrY - Recognition rate of test samples.
% alp - Van Ness alpha parameter.
% tt  - CPU total time in seconds of covariance matrices calculation.
%
% Input 
% X   - Matrix of training set, whose rows represent training samples.
% Y   - Matrix of test set, whose rows represent test samples.
% ns  - Number of classes (or groups).
% nt  - Number of training samples of each class.
% nv  - Number of test samples of each class.
% h   - Parzen window width (must be equal for all classes).
%
% Obs : Samples of same group must be placed together in X and Y.
%       Also, nt and nv must be equal for all groups.
%
% Carlos Thomaz, DoC-IC/London, 16/may/2002.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargin  ~= 6, error('Requires six input arguments.'), end
if (rem(size(X,1),nt)), error('Number of samples per group must be equal.'),end

%-------------------------------------------------------------------------------
% Initialisation and Van Ness covariance approximation
%-------------------------------------------------------------------------------

p = size(X,2);                       % Number of variables (dimension)
[alp,tt] = vness(X,ns,nt,h);         % Van Ness covariance approximation

s = 1;                               % Sample index to calculate Sgroup

for i = 1:ns
  S = cov(X(s:nt*i,:));
  t0= cputime;
  S = diag(diag(alp.*S));
  tt= tt + (cputime-t0);
  eval(['S' num2str(i) '= S;' ]);
  s = s + nt;
end

%-------------------------------------------------------------------------------
% Training set recognition
%-------------------------------------------------------------------------------

nx = size(X,1);

for i = 1 : nx
    s = 1;
    Dm= -inf;
    x = X(i,:);
    for j = 1 : ns
        S = eval(['S' num2str(j)]);
        Dj= 0;
        for k = s : nt*j
            xk = X(k,:);
            dk = (x-xk)*(inv(S))*((x-xk)');
            Dj = Dj + exp(-dk/(2*h^2));
        end
        Dj = Dj/(nt*(2*pi^(p/2))*(h^p)*(sqrt(det(S))));
        if (Dj > Dm),Dm = Dj;g = j;end
        s = s + nt;
    end
    RidX(i,:) = g;
end

%-------------------------------------------------------------------------------
% Test set recognition
%-------------------------------------------------------------------------------

ny = size(Y,1);

for i = 1 : ny
    s = 1;
    Dm= -inf;
    y = Y(i,:);
    for j = 1 : ns
        S = eval(['S' num2str(j)]);
        Dj= 0;
        for k = s : nt*j
            xk = X(k,:);
            dk = (y-xk)*(inv(S))*((y-xk)');
            Dj = Dj + exp(-dk/(2*h^2));
        end
        Dj = Dj/(nt*(2*pi^(p/2))*(h^p)*(sqrt(det(S))));
        if (Dj > Dm),Dm = Dj;g = j;end
        s = s + nt;
    end
    RidY(i,:) = g;
end

%-------------------------------------------------------------------------------
% Calculates the recognition rate
%-------------------------------------------------------------------------------

rrX = cmatch(RidX,ns,nt)/(ns*nt);
rrY = cmatch(RidY,ns,nv)/(ns*nv);

%-------------------------------------------------------------------------------
