function [rrX,rrY,RidX,RidY] = ldaeuc(X,Y,ns,nt,nv,nmda)
% [rrX,rrY]=ldaeuc(X,Y,ns,nt,nv,nmda)
% Calculates the recognition rate of LDA + Euclidean distance.
%
% Output
% rrX    - Recognition rate of training faces.
% rrY    - Recognition rate of testing faces.
%
% Input
% dbpath - Path where image PGM faces are located (string).
% ns     - Number of distinct subjects (groups) to be readen.
% nt     - Number of photos of each subject to be used as training face.
% nv     - Number of photos of each subject to be used as testing face.
% nmda   - Reduction dimension. Number of eigenvectors to MDA.
%
% Carlos Thomaz, DoC-IC/London, 10/dec/2003.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargout ~= 4, error('Requires two output arguments.'), end
if nargin  ~= 6, error('Requires six input arguments.'),  end

%-------------------------------------------------------------------------------
% Computation of Multivariate Discriminant Analysis MDA with MECS
%-------------------------------------------------------------------------------

[ZX,P,K,M] = mda(X,ns,nt,nmda);         % MDA Eigenvectors of PCA known faces

O  = ones(size(Y,1),1);                 % Matrix all ones
ZY = Y-(O*M);                           % Transform to zero means variables

Xmda = ZX * P;
Ymda = ZY * P;

%-------------------------------------------------------------------------------
% Euclidean distance classifier
%-------------------------------------------------------------------------------

[rrX,rrY,RidX,RidY] = euc(Xmda,Ymda,ns,nt,nv);

%-------------------------------------------------------------------------------
