function runpzw
% Runs Iris Plant database recognition (Parzen Window classifier)
% See lxyirisp.m for more details about the database
%
% Carlos Thomaz, DoC-IC/London, 28/jan/2002.

%-------------------------------------------------------------------------------
% Initialization
%-------------------------------------------------------------------------------

fid = fopen('irispzw.txt','w');
fprintf(fid,'Clss;TrainSs;TestSs;Fs;RRX;RRY;h\r\n');
fclose(fid);

ns = 3;                                              % # classes
nf = 4;                                              % # features (dimension)
hw = [0.1;0.3;1;3;10];                               % Parzen window (h)
nw = [5 45;6 44;8 42;10 40;15 35;20 30;25 25];       % # training/test window

%-------------------------------------------------------------------------------
% Runs the recognition
%-------------------------------------------------------------------------------

for i = 1:size(hw,1)
  h = hw(i);
  for j = 1:size(nw,1)
    nt= nw(j,1);
    nv= nw(j,2);
    for k = 1:25
      [X,Y] = lxyirisp(nt,nv,k);
      [rrX,rrY] = pzw(X,Y,ns,nt,nv,h);
      fid = fopen('irispzw.txt','a');
      fprintf(fid,'%d;%d;%d;%d;%f;%f;%d',ns,nt,nv,nf,rrX,rrY,h);
      fprintf(fid,'\r\n');
      fclose(fid);
    end
  end
end

%-------------------------------------------------------------------------------
