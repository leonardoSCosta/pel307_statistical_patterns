function [Z,P,M] = mdadirec(X,ns,nt,n)
% [Z,P,M]=MDADIREC(X,ns,nt,n)
%
% Z - Matrix X having zero means (total sample deviations).
% P - Eigenvectors(sorted) of matrix Z. Each column represents an eigenvector.
% M - Variables Means of matrix X (line vector).
%
% X - Matrix containing the train. set, whose each line points to a face data.
% ns- Number of distinct subjects (groups) readen.
% nt- Number of photos of each subject used as training face (must be equal).
% n - Reduction of dimension.
%
% Reference:
% Hua Yu and Jie Yang
% A direct LDA algorithm for high-dim data with application to face recognition
% Pattern Recognition, 34, 2067-2070, 2001.
%
% Carlos Thomaz, Doc-IC/London, 15/oct/2002.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if ((n <= 0) | (n>size(X,2))), error('Reduction of dimension (n) invalid.'),end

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
% Direct LDA algorithm proposed by Hua Yu and Jie Yang
%-------------------------------------------------------------------------------

[Vb,Db] = eig(Sb);

[ks,ki] = sort(diag(Db));
ki = flipud(ki);

Vy = Vb(:,ki(1:n));
Dy = Vy'*Sb*Vy;
Vz = Vy*(Dy^(-0.5));

[Vu,Dw] = eig((Vz'*Sw*Vz));

P = ((Dw^(-0.5))*Vu'*Vz')';

%-------------------------------------------------------------------------------
