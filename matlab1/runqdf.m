function runqdf
% Runs Iris Plant database recognition (QDF classifier)
% See lxyirisp.m for more details about the database
%
% Carlos Thomaz, DoC-IC/London, 28/jan/2002.

%-------------------------------------------------------------------------------
% Initialization
%-------------------------------------------------------------------------------

fid = fopen('irisqdf.txt','w');
fprintf(fid,'Clss;TrainSs;TestSs;Fs;RRX;RRY\r\n');
fclose(fid);

ns = 3;                                              % # classes
nf = 4;                                              % # features (dimension)
nw = [6 44;8 42;10 40;15 35;20 30;25 25];       % # training/test window

%-------------------------------------------------------------------------------
% Runs the recognition
%-------------------------------------------------------------------------------

for j = 1:size(nw,1)
    nt= nw(j,1);
    nv= nw(j,2);
    for k = 1:25
        [X,Y] = lxyirisp(nt,nv,k);
        [rrX,rrY] = qdf(X,Y,ns,nt,nv);
        fid = fopen('irisqdf.txt','a');
        fprintf(fid,'%d;%d;%d;%d;%f;%f',ns,nt,nv,nf,rrX,rrY);
        fprintf(fid,'\r\n');
        fclose(fid);
    end
end

%-------------------------------------------------------------------------------
