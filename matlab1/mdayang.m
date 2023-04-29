function [Z,T,M,nmda] = mdayang(X,ns,nt,d)
% [Z,T,M,nmda]=MDAYANG(X,ns,nt,d)
%
% Z - Matrix X having zero means (total sample deviations).
% T - Yang's transformation matrix. Each column represents an eigenvector.
% M - Variables Means of matrix X (line vector).
% nmda - Dimension of the LDA reduction step.
%
% X - Matrix containing the train. set, whose each line points to a face data.
% ns- Number of distinct subjects (groups) readen.
% nt- Number of photos of each subject used as training face (must be equal).
% d - Number of largest eigenvalues to retain.
%
% Reference:
% Jian Yang and Jing-yu Yang
% Why can LDA be performed in PCA transfomed space
% Pattern Recognition, 36, 563-566, 2003.
%
% Carlos Thomaz, Doc-IC/London, 06/feb/2003.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if (d < 0), error('Number of largest eigenvalues (d) invalid.'),end

%-------------------------------------------------------------------------------
% Auxiliar Matrices
%-------------------------------------------------------------------------------

O = ones(size(X,1),1);     % Auxiliar Matrix (all ones)
H = repeatc(eye(ns),nt)';  % Auxiliar Matrix (ones and zeros)
M = mean(X);               % Matrix of Total sample mean
Mg= meang2(X,nt);           % Matrix of Group sample mean
W = X-(H*Mg);              % Matrix of Within-Groups deviations
B = (H*Mg)-(O*M);          % Matrix of Between-Groups deviations
Z = X-(O*M);               % Matrix of Total sample deviations

Sw= W'*W;                  % Within-Group scatter matrix
Sb= B'*B;                  % Between-Group scatter matrix

St= Sb + Sw;               % Total scatter matrix

%-------------------------------------------------------------------------------
% OFLD algorithm
%-------------------------------------------------------------------------------

q = 0;
m = size(Sw,1);

[V,D] = eig(Sw);
[ks,ki] = sort(diag(D));
K  = flipud(ks);
ki = flipud(ki);
P  = V(:,ki(1:m));

while (round(K(q+1)) > 0), q=q+1; end

l = m-q;

P1 = P(:,q+1:m);
P2 = P(:,1:q);

Sb1 = P1'*Sb*P1;
[V,D] = eig(Sb1);
Z1 = V;

Sb2 = P2'*Sb*P2;
St2 = P2'*St*P2;
[V,D] = eig((inv(St2)*Sb2));
[ks,ki] = sort(diag(D));
ki = flipud(ki);
Z2 = V(:,ki(1:d));

Y1 = P1*Z1;
Y2 = P2*Z2;

T = [Y1,Y2];
nmda = l+d;

%-------------------------------------------------------------------------------
