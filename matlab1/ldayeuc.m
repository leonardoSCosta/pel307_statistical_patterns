function [rrX,rrY,npca,nmda] = ldayeuc(X,Y,ns,nt,nv,d)
% [rrX,rrY,npca,nmda]=ldayeuc(X,Y,ns,nt,nv,d)
% Calculates the recognition rate of LDA Yang + Euclidean distance.
%
% Output
% rrX    - Recognition rate of training faces.
% rrY    - Recognition rate of testing faces.
% npca   - Dimension of the PCA reduction step used.
% nmda   - Dimension of the LDA reduction step used.
%
% Input
% dbpath - Path where image PGM faces are located (string).
% ns     - Number of distinct subjects (groups) to be readen.
% nt     - Number of photos of each subject to be used as training face.
% nv     - Number of photos of each subject to be used as testing face.
% d      - Number of the largest eigenvalues to retain in the LDA step.
%
% Carlos Thomaz, DoC-IC/London, 10/dec/2003.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargout ~= 4, error('Requires four output arguments.'), end
if nargin  ~= 6, error('Requires six input arguments.'),  end

%-------------------------------------------------------------------------------
% Computation of the Yang MDA approach
%-------------------------------------------------------------------------------

%---- Firstly, PCA approach based on the total scatter matrix's rank -----------

O = ones(size(X,1),1);     % Auxiliar Matrix (all ones)
H = repeatc(eye(ns),nt)';  % Auxiliar Matrix (ones and zeros)
M = mean(X);               % Matrix of Total sample mean
Mg= meang2(X,nt);           % Matrix of Group sample mean
W = X-(H*Mg);              % Matrix of Within-Groups deviations
Sw= W'*W;                  % Within-Group scatter matrix
B = (H*Mg)-(O*M);          % Matrix of Between-Groups deviations
Sb= B'*B;                  % Between-Group scatter matrix

St= Sb + Sw;               % Total scatter matrix
npca = rank(St);

[ZX,P,K,M] = pca(X,npca);  % Eigenfaces (PCA) of training set
O  = ones(size(Y,1),1);    % Matrix all ones
ZY = Y-(O*M);              % Transform Testing matrix to "zero" means variables

ZX = ZX * P;               % Transform known faces from image to face space
ZY = ZY * P;               % Transform unknown faces

%---- Then, the OFLD approach is applied ---------------------------------------

[ZZX,ZP,ZM,nmda] = mdayang(ZX,ns,nt,d);    % Yang MDA eigenvectors
ZO  = ones(size(ZY,1),1);                  % Matrix all ones
ZZY = ZY-(ZO*ZM);                          % Transform to zero means variables

Xmda = ZZX * ZP;
Ymda = ZZY * ZP;

%-------------------------------------------------------------------------------
% Euclidean distance classifier
%-------------------------------------------------------------------------------

[rrX,rrY] = euc(Xmda,Ymda,ns,nt,nv);

%-------------------------------------------------------------------------------
