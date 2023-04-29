function [rrX,rrY,np] = ldaleuc(X,Y,ns,nt,nv,nmda)
% [rrX,rrY,np]=ldaleuc(X,Y,ns,nt,nv,nmda)
% Calculates the recognition rate of LDA Li-Fen Chen + Euclidean distance.
%
% Output
% rrX    - Recognition rate of training faces.
% rrY    - Recognition rate of testing faces.
% np     - Number of valid discriminant vectors based on the Sw null space.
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

if nargout ~= 3, error('Requires three output arguments.'), end
if nargin  ~= 6, error('Requires six input arguments.'),  end

%-------------------------------------------------------------------------------
% Computation of Multivariate Discriminant Analysis
%-------------------------------------------------------------------------------

[ZX,P,M,np] = mdalifen(X,ns,nt,nmda);   % MDA Li-Fen Chen eigenvectors

O  = ones(size(Y,1),1);                 % Matrix all ones
ZY = Y-(O*M);                           % Transform to zero means variables

Xmda = ZX * P;
Ymda = ZY * P;

%-------------------------------------------------------------------------------
% Euclidean distance classifier
%-------------------------------------------------------------------------------

[rrX,rrY] = euc(Xmda,Ymda,ns,nt,nv);

%-------------------------------------------------------------------------------
