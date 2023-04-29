function [alp,tt] = vness(X,ns,nt,h)
% [alp,tt] = vness(X,ns,nt,h)
% The alpha value of the Van Ness Parzen covariance estimator is selected so
% that the leave-one-out classification accuracy is maximized.
%
% Output
% alp - The best LOOL Van Ness alpha smoothing covariance parameter.
% tt  - CPU total time in seconds of alpha calculation.
%
% Input
% X  - Matrix of training set, whose rows are observations.
% ns - Number of classes to classify.
% nt - Number of observations of each class.
% h  - Parzen window width (assumed equal for all classes).
%
% IMPORTANT : Observations of same group must be placed together in X.
%             Also, nt must be equal for all groups.
%
% Reference:
% John Van Ness, On the Dominance of Non-Parametric Bayes Rule Discriminant
% Algorithms in High Dimensions, Pattern Recognition, Vol. 12, pp. 355-368
% 1980.
%
% Carlos Thomaz, DoC-IC/London, 16/may/2002.

%-------------------------------------------------------------------------------
% Validation
%-------------------------------------------------------------------------------

if nargin ~= 4, error('Requires four input arguments.') , end

if (ns <  1) , error('Invalid number of classes.'),end
if (nt <  1) , error('Invalid number of training observations.'),end

if (rem(size(X,1),nt)), error('Number of samples per group must be equal.'),end

%-------------------------------------------------------------------------------
% Initialization and Sample Group Mean and Covariance Matrices
%-------------------------------------------------------------------------------

a = [0.2 0.4 0.6 0.8 1.0 1.2 1.4 1.6 1.8];  % Alpha grid suggested by Van Ness
p = size(X,2);                              % Number of parameters (dimension)
Mg= meang2(X,nt);                            % Matrix of group sample mean
s = 1;

for i = 1:ns
  eval(['S' num2str(i) '= cov(X(s:nt*i,:));' ]);
  s = s + nt;
end

%-------------------------------------------------------------------------------
% Leave one out computation repeated for several alphas
% Value with the maximum classification accuracy is selected.
%-------------------------------------------------------------------------------

nx = size(X,1);                      % Number of observations
mmisc = inf;                         % Minimum misclassification index

t0 = cputime;                        % Cpu total time for VNESS computation

for v = 1 : size(a,2)
    misc = 0;
    for i = 1 : nx
        Dm= -inf;
        s = 1;
        x = X(i,:);
        jx= floor((i-1)/nt)+1;
        for j = 1 : ns
            Dj= 0;
            S = eval(['S' num2str(j)]);
            if (j==jx)
               m = Mg(jx,:);
               S = ((nt-1)/(nt-2))*(S-(nt/((nt-1)^2))*((x-m)'*(x-m)));
               S = diag(diag(a(v).*S));
               for k = s : nt*j
                   xk = X(k,:);
                   if xk~=x
                      dk = (x-xk)*(inv(S))*((x-xk)');
                      Dj = Dj + exp(-dk/(2*h^2));
                   end
               end
               Dj = Dj/((nt-1)*(2*pi^(p/2))*(h^p)*(sqrt(det(S))));
            else
               S = diag(diag(a(v).*S));
               for k = s : nt*j
                   xk = X(k,:);
                   dk = (x-xk)*(inv(S))*((x-xk)');
                   Dj = Dj + exp(-dk/(2*h^2));
               end
               Dj = Dj/(nt*(2*pi^(p/2))*(h^p)*(sqrt(det(S))));
            end
            if (Dj > Dm),Dm=Dj;g = j;end
            s = s + nt;
        end
        if (g~=jx),misc=misc+1;end
    end
    if (misc<=mmisc),mmisc=misc;alp=a(v);end
end

tt = cputime - t0;

%-------------------------------------------------------------------------------
