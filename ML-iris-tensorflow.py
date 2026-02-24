#Importação das blibiotecas necessárias
import tensorflow as tf
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

#Lendo os dados e criando uma tabela com eles
iris = load_iris()
x = iris.data
y = iris.target
df=pd.DataFrame(x)
df.columns=['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
df['target']=y

#Definindo uma padronização com o StandardScaler e transformando a tabela original
padrao=StandardScaler().fit(df)
df_padrao=padrao.transform(df)
#Criando uma nova tabela com os dados padronizados
df_padrao=pd.DataFrame(df_padrao)
df_padrao.columns=['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)','target']
#Armazenando a tabela anterior sem o "y"/"target" para não haver a padronização desses dados
df_padrao_sem_target=df_padrao.drop('target',axis=1)
#Armazenando nosso "y" da tabela original para não haver distúrbio nos resultados
df_target=df['target']

#Divisão do treinamento com o dado padronizado(x) e o "target" original(y),e o teste para validação
X_train,X_test,y_train,y_test=train_test_split(df_padrao_sem_target,df_target,test_size=0.3,random_state=30)

#Definiçao do modelo para "Sequential" para camadas simples e lineares
model=tf.keras.models.Sequential()
#Definição da entrada por 4 características da flor
model.add(tf.keras.layers.Input(shape=(4,)))
#Definição dos neurõnios das duas camadas ocultas e ativação "relu"
model.add(tf.keras.layers.Dense(units=64,activation='relu' ))
model.add(tf.keras.layers.Dense(units=32,activation='relu' ))
#Definição da saída para as 4 possibilidades e ativação "softmax" para classificação única
model.add(tf.keras.layers.Dense(units=3,activation='softmax'))
#Configurando o modelo para otimizar,avaliar a perda,e medir o desempenho
model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])

#Treinando o modelo 25 vezes
model.fit(X_train,y_train,epochs=25)
#Avaliando desempenho do modelo
model.evaluate(X_test,y_test)

#Previsão com os dados anteriores
previsao=model.predict(df_padrao_sem_target)
#Pegando a classe prevista e convertendo em um array para manipular
classe_prevista = tf.argmax(previsao, axis=1).numpy()
#Utilizando a tabela original sem o "target" como base e adicionando a previsão
df_resultado = df.drop('target',axis=1)
df_resultado['classe prevista'] = classe_prevista
#Imprimindo a tabela modificada
print(df_resultado.head())