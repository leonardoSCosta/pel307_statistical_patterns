function [rrX,rrY] = dkleuc(dbpath,ns,nt,nv,npca,nmda,rn)
% [rrX,rrY]=dkleuc(dbpath,ns,nt,nv,npca,nmda,rn)
% Calculates the recognition rate of (PCA+MDA=DKL) + Euclidean distance.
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
% npca   - Number of eigenvectors to be considered in PCA reduction.
% nmda - Reduction dimension. Number of eigenvectors to MDA.
% rn     - Run number to load respective random photos (photos??.rnd)
%
% Carlos Thomaz, DoC-IC/London, 09/oct/2002.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargout ~= 2, error('Requires two output arguments.'), end
if nargin  ~= 7, error('Requires seven input arguments.'),  end

if rn <= 0 , error('Run number invalid.'),end
if rn >  25, error('Run number invalid.'),end

if (~isstr(dbpath)),  error('Dbpath must be a string.'),end
if (npca <=  0),      error('Number of Eigenvectors invalid.'),end
if (npca >= (ns*nt)), error('Number of Eigenvectors invalid.'),end

%-------------------------------------------------------------------------------
% Initialization
%-------------------------------------------------------------------------------

m  = 32;                                   % Image resolution. #Pixels (lines)
n  = 32;                                   % Image resolution. #Pixels (columns)

[X,Y] = lXYface1(dbpath,ns,nt,nv,m,n,rn);  % Load train/test matrix faces

%-------------------------------------------------------------------------------
% Computation of Principal Component Analysis (PCA)
%-------------------------------------------------------------------------------

[ZX,P,K,M] = pca(X,npca);  % Eigenfaces (PCA) of training set

O  = ones(size(Y,1),1);    % Matrix all ones
ZY = Y-(O*M);              % Transform Testing matrix to "zero" means variables

Xpca = ZX * P;             % Transform known faces from image to face space
Ypca = ZY * P;             % Transform unknown faces from image to face space

%-------------------------------------------------------------------------------
% Computation of Multivariate Discriminant Analysis (MDA) of PCA projections
%-------------------------------------------------------------------------------

[ZX,P,K,M] = mda(Xpca,ns,nt,nmda);  % MDA Eigenvectors of PCA known faces

O  = ones(size(Ypca,1),1);          % Matrix all ones
ZY = Ypca-(O*M);                    % Transform to zero means variables

Xmda = ZX * P;                      % Transform PCA known faces to MDA space
Ymda = ZY * P;                      % Transform PCA unknown faces to MDA space

%-------------------------------------------------------------------------------
% Euclidean distance classifier
%-------------------------------------------------------------------------------

[rrX,rrY] = euc(Xmda,Ymda,ns,nt,nv);

%-------------------------------------------------------------------------------
