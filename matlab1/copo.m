function [bSm,bk] = copo(Sp,Sg)
% [bSm,bk] = copo(Sp,Sg)
% A pseudo-maximum likelihood estimate of the covariance matrix is selected so
% that a best fit to the training sample is achieved.
%
% Output
% bSm - The Smix matrix based on the Sgroup/Spooled selection.
% bk  - The number of Sg eigenvalues preserved.
%
% Input 
% Sp  - Spooled (common) covariance matrix.
% Sg  - Sample group covariance matrix.
%
% Carlos Thomaz, DoC-IC/London, 21-may-2001.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargin ~= 2, error('Requires two input arguments.') , end

%-------------------------------------------------------------------------------
% Initialization
% Sm eigenvectors put in Sg eigenvalues descending order
%-------------------------------------------------------------------------------

p  = size(Sp,1);                            % Number of variables (dimension)

Sm = Sp + Sg;                               % Linear combination of Sp and Sg
[Qm,Dm] = eig(Sm);                          % Eigenvectors/values of Sm

Dg = Qm'*Sg*Qm;                             % Sg covariance on Sm eigenspace
[Ks,Ki] = sort(diag(Dg));                   % Sg diagonal in descending order
Ki = flipud(Ki);

nQm = Qm(:,Ki(1:p));                        % Sm eigenvectors (Dg desc. order)

nDp = diag(nQm'*Sp*nQm);                    % Sp diagonal values nQm space
nDg = diag(nQm'*Sg*nQm);                    % Sg diagonal values nQm space

%-------------------------------------------------------------------------------
% Mixture Covariance Matrix
%-------------------------------------------------------------------------------

bk  = rank(Sg);                             % No. of Sg eigenvalues to preserve
bDm = diag([nDg(1:bk);nDp((bk+1):p)]);
bSm = nQm*bDm*nQm';

%-------------------------------------------------------------------------------
