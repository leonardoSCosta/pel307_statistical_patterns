function [rrX,rrY,Vw] = smixqdf(X,Y,ns,nt,nv)
% [rrX,rrY,Vw] = smixqdf(X,Y,ns,nt,nv)
% Quadratic discriminant classifier (QDF) using SMIX approach.
%
% Output
% rrX - Recognition rate of training samples.
% rrY - Recognition rate of test samples.
% Vw  - The mixing parameter (w) vector of all groups.
%
% Input
% X   - Matrix of training set, whose each row represents a training sample.
% Y   - Matrix of testing set, whose each row represents a testing sample.
% ns  - Number of distinct subjects (groups) readen.
% nt  - Number of photos of each subject used as training face.
% nv  - Number of test samples of each class.
%
% Obs : Samples of same group must be placed together in both X and Y.
%       Also, [nt,nv] must be equal for all groups.
%
% Carlos Thomaz, DoC-IC/London, 25/sep/2001.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargout ~= 3, error('Requires three output arguments.') , end
if nargin  ~= 5, error('Requires five input arguments.') , end

if (rem(size(X,1),nt)), error('Number of samples per group must be equal.'),end

%-------------------------------------------------------------------------------
% Spooled scatter matrix
%-------------------------------------------------------------------------------

Mg= meang2(X,nt);                     % Matrix of group sample mean

H = repeatc(eye(ns),nt)';            % Auxiliar Matrix (ones and zeros)
W = X-(H*Mg);                        % Matrix of Within-Groups deviations
Sw= W'*W;                            % Within-Group scatter matrix
Sp= Sw./(size(X,1)-ns);              % Matrix of pooled Within-Groups

%-------------------------------------------------------------------------------
% Sample group matrices (Si)
% Smx estimation based on leave-one-out optimization
%-------------------------------------------------------------------------------

s = 1;                               % Sample index to calculate Sgroup
for i = 1:ns
  Sg = cov(X(s:nt*i,:));
  w = smix(X(s:nt*i,:),Sp,Sg,ns);
  Smx = w*Sp + (1-w)*Sg;
  eval(['Sm' num2str(i) '= Smx;' ]);
  Vw(i)=w;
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
