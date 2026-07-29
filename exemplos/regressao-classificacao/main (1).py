import numpy as np
import matplotlib.pyplot as plt
from LinearRegression import LinearRegression, MeanModel

data = np.loadtxt("Solubilidade.csv",delimiter=',')

fig = plt.figure(1)
ax = fig.add_subplot(projection='3d')
ax.set_xlabel("Número de carbono")
ax.set_ylabel("Peso Molecular")
ax.set_zlabel("Solubilidade")
ax.scatter(data[:,0], data[:,1], data[:,2], c = 'magenta', edgecolor='k')

X = data[:,:-1]
y = data[:,-1:]
N,p = X.shape
lr = LinearRegression(X, y, False)
lr.fit()

x1 = np.linspace(0, 35)
x2 = np.linspace(0, 700)
X1, X2 = np.meshgrid(x1,x2)
X_plot = np.concatenate((
    X1.reshape(len(x1),len(x1),1),
    X2.reshape(len(x1),len(x1),1)
),axis = 2)
Y_plot = lr.predict(X_plot)[:,:,0]
ax.scatter(0,0,0, marker = 'x', s=100)
# ax.plot_surface(X1, X2, Y_plot, cmap = 'winter', rstride = 10, cstride =10,alpha=.3)


lr2  = LinearRegression(X, y)
lr2.fit()
Y_plot = lr2.predict(X_plot)[:,:,0]
y_hat = lr2.predict(X)
epsilon = y - y_hat
ax.plot_surface(X1, X2, Y_plot, cmap = 'jet', rstride = 10, cstride =10,alpha=.3)


media = MeanModel(y)
media.fit()

Y_plot = media.predict(X_plot)
# ax.plot_surface(X1, X2, Y_plot, cmap = 'summer', rstride = 10, cstride =10,alpha=.3)

plt.figure(2)
plt.hist(epsilon, color='teal',edgecolor='k')
plt.title(f"Média {np.mean(epsilon)}")
plt.show()



bp = 1