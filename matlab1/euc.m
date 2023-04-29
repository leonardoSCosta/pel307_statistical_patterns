function [rrX,rrY,RidX,RidY] = euc(X,Y,ns,nt,nv)
% [rrX,rrY] = euc(X,Y,ns,nt,nv)
% Euclidean distance classifier (EUC), that is, QDF+Identity
%
% Output
% rrX    - Recognition rate of training samples.
% rrY    - Recognition rate of testing samples.
%
% Input
% X    - Matrix of training set, whose each row represents a training sample.
% Y    - Matrix of testing set, whose each row represents a testing sample.
% ns   - Number of distinct subjects (groups) readen.
% nt   - Number of training samples of each class.
% nv   - Number of test samples of each class.
%
% Obs : Samples of same group must be placed together in both X and Y.
%       Also, nt must be equal for all groups.
%
% Carlos Thomaz, DoC-IC/London, 03/aug/2001.

%-------------------------------------------------------------------------------
% Validation/Initialization
%-------------------------------------------------------------------------------

if nargout ~= 4, error('Requires two output arguments.') , end
if nargin  ~= 5, error('Requires five input arguments.') , end

Mg = meang2(X,nt);                    % Matrix of group sample mean

%-------------------------------------------------------------------------------
% Training/Test sets recognition
%-------------------------------------------------------------------------------

g = 0;

nx = size(X,1);
for i = 1 : nx
    dm= inf;
    x = X(i,:);
    for j = 1 : ns
        m = Mg(j,:);
        d = (x-m)*(x-m)';
        if (d < dm), dm=d; g=j; end
    end
    RidX(i,:) = g;
end

ny = size(Y,1);
for i = 1 : ny
    dm= inf;
    y = Y(i,:);
    for j = 1 : ns
        m = Mg(j,:);
        d = (y-m)*(y-m)';
        if (d < dm), dm=d; g=j; end
    end
    RidY(i,:) = g;
end

%-------------------------------------------------------------------------------
% Calculates the recognition rate
%-------------------------------------------------------------------------------

rrX = cmatch(RidX,ns,nt)/sum(nt);
rrY = cmatch(RidY,ns,nv)/sum(nv);

%-------------------------------------------------------------------------------
