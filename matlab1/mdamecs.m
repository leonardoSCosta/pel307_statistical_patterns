function [Z,P,K,M] = mdamecs(X,ns,nt,n)
% [Z,P,K,M]=MDAMECS(X,ns,nt,n)
%
% Z - Matrix X having zero means (total sample deviations).
% P - Eigenvectors(sorted) of matrix Z. Each column represents an eigenvector.
% K - Eigenvalues (sorted) of matrix Z. It is a column vector.
% M - Variables Means of matrix X (line vector).
%
% X - Matrix containing the train. set, whose each line points to a face data.
% ns- Number of distinct subjects (groups) readen.
% nt- Number of photos of each subject used as training face (must be equal).
% n - Reduction of dimension (n <= ns-1).
%
% Obs: Within-Group scatter matrix is optimized by MECS approach on Sp and I.
%
% Carlos Thomaz, Doc-IC/London, 07/oct/2002.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if ((n <= 0) | (n>=size(X,1))), error('Reduction of dimension (n) invalid.'),end
if (n>size(X,2)), error('Reduction of dimension (n) invalid.'),end

%-------------------------------------------------------------------------------
% Useful and auxiliar matrices
%-------------------------------------------------------------------------------

O = ones(size(X,1),1);               % Auxiliar Matrix (all ones)
H = repeatc(eye(ns),nt)';            % Auxiliar Matrix (ones and zeros)

M = mean(X);                         % Matrix of Total sample mean
Mg= meang2(X,nt);                     % Matrix of Group sample mean
Z = X-(O*M);                         % Matrix of Total sample deviations

W = X-(H*Mg);                        % Matrix of Within-Groups deviations
Sw= W'*W;                            % Within-Group scatter matrix

B = (H*Mg)-(O*M);                    % Matrix of Between-Groups deviations
Sb= B'*B;                            % Between-Group scatter matrix

%-------------------------------------------------------------------------------
% MDA with MECS approach on blending Sp and I
%-------------------------------------------------------------------------------

Sp= Sw./(size(X,1)-ns);              % Matrix of pooled Within-Groups
p = size(Sp,1);                      % Dimension

Ip = (trace(Sp)./p).*eye(p);         % Identity matrix scaled

Sm = mecs(Sp,Ip);                    % MECS approach
Sw = Sm.*(size(X,1)-ns);             % New Within-Group scatter matrix

[Qv,Qa] = eig((inv(Sw)*Sb));         % MDA - Qv eigenvectors and Qa eigenvalues

%-------------------------------------------------------------------------------
% Sort
% Sort in descending order the eigenvalues.
% Eigenvectors whose have the biggest eigenvalues at the beginning of the matrix
%-------------------------------------------------------------------------------

[Ks,Ki] = sort(diag(Qa));
Ki = flipud(Ki);

P  = Qv(:,Ki(1:n));
K  = flipud(Ks);

%-------------------------------------------------------------------------------
