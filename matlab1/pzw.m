function [rrX,rrY] = pzw(X,Y,ns,nt,nv,h)
% [rrX,rrY] = pzw(X,Y,ns,nt,nv,h)
% Parzen Window classifier (PZW).
%
% Output
% rrX - Recognition rate of training samples.
% rrY - Recognition rate of test samples.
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
%
% Carlos Thomaz, DoC-IC/London, 10/jan/2002.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargout ~= 2, error('Requires two output arguments.') , end
if nargin  ~= 6, error('Requires six input arguments.') , end

if ((size(X,1)/ns)<=size(X,2)), rrX=0.00; rrY=0.00; return; end

%-------------------------------------------------------------------------------
% Initialisation and Sample group covariance matrices
%-------------------------------------------------------------------------------

p = size(X,2);                       % Number of variables (dimension)
s = 1;                               % Sample index to calculate Sgroup

for i = 1:ns
  eval(['S' num2str(i) '=cov(X(s:sum(nt(1:i)),:));' ]);
  s = s + nt(i);
end

%-------------------------------------------------------------------------------
% Training set recognition
%-------------------------------------------------------------------------------

nx = size(X,1);

for i = 1 : nx
    s = 1;
    Dm= -inf;
    x = X(i,:);
%     fprintf("N (%d/%d)\n",i, nx);
    for j = 1 : ns
        S = eval(['S' num2str(j)]);
        Dj= 0;
        for k = s : sum(nt(1:j))
            xk = X(k,:);
            dk = (x-xk)*(inv(S))*((x-xk)');
            Dj = Dj + exp(-dk/(2*h^2));
        end
        Dj = Dj/(nt(j)*(2*pi^(p/2))*(h^p)*(sqrt(det(S))));
        if (Dj > Dm),Dm = Dj;g = j;end
        s = s + nt(j);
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
        for k = s : sum(nt(1:j))
            xk = X(k,:);
            dk = (y-xk)*(inv(S))*((y-xk)');
            Dj = Dj + exp(-dk/(2*h^2));
        end
        Dj = Dj/(nt(j)*(2*pi^(p/2))*(h^p)*(sqrt(det(S))));
        if (Dj > Dm),Dm = Dj;g = j;end
        s = s + nt(j);
    end
    RidY(i,:) = g;
end

%-------------------------------------------------------------------------------
% Calculates the recognition rate
%-------------------------------------------------------------------------------

rrX = cmatch(RidX,ns,nt)/sum(nt);
rrY = cmatch(RidY,ns,nv)/sum(nv);

%-------------------------------------------------------------------------------
