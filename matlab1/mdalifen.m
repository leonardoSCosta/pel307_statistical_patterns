function [Z,P,M,np] = mdalifen(X,ns,nt,nmda)
% [Z,P,M,np]=MDALIFEN(X,ns,nt,nmda)
%
% Z - Matrix X having zero means (total sample deviations).
% P - Eigenvectors(sorted) of matrix Z. Each column represents an eigenvector.
% M - Variables Means of matrix X (line vector).
% np- Number of valid discriminant vectors based on the null space of Sw.
%
% X - Matrix containing the train. set, whose each line points to a face data.
% ns- Number of distinct subjects (groups) readen.
% nt- Number of photos of each subject used as training face (must be equal).
% nmda - Reduction of dimension (necessary whenever Sw is non-singular).
%
% Reference:
% Li-Fen Chen, Hong-Yuan Mark Liao, Ming-Tat Ko, Ja-Chen Lin, and Gwo-Jong Yu
% A new LDA-based face recognition system which can solve the small size problem
% Pattern Recognition, 33, 1713-1726, 2000.
%
% Carlos Thomaz, Doc-IC/London, 16/oct/2002.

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
% Li-Fen Chen LDA algorithm
%-------------------------------------------------------------------------------

np= 0;
n = size(Sw,1);
r = rank(Sw);

if r==n
   [V,D] = eig(((inv(Sb+Sw))*Sb));
   [ks,ki] = sort(diag(D));
   ki = flipud(ki);
   P  = V(:,ki(1:nmda));
   np = nmda;
else
   q = 0;
   [V,D] = eig(Sw);
   [ks,ki] = sort(diag(D));
   K  = flipud(ks);
   ki = flipud(ki);
   Q = V(:,ki(1:n));
   while (round(K(q+1)) > 0), q=q+1; end
   Q = Q(:,q+1:n);                              % Sw null space
   [V,D] = eig((Q*Q'*Sb*(Q*Q')'));
   [ks,ki] = sort(diag(D));
   K  = flipud(ks);
   ki = flipud(ki);
   while (round(K(np+1)) > 0), np=np+1; end     % Positive eigenvalues only
   P = V(:,ki(1:np));
end

%-------------------------------------------------------------------------------
