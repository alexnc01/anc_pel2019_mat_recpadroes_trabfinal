#!/usr/bin/env python
# coding: utf-8

# # UERJ - PEL - 2020-2
# ## Disciplina: Reconhecimento de Padrões
# ### Trabalho de Encerramento da Disciplina
# ---
# Aluno: Alexandre N. Cardoso
# 
# ---
# 
# Este caderno contém código utilizado em experimento atinente à proposta de tabalho final da disciplina "Reconhecimento de Padrões". Trata-se do exame de um cenário com dados sobre os esforços de imunização contra COVID-19 pelo mundo e informações socioeconômicas dos países considerados.
# 
# ---

# In[1]:


# Bibliotecas necessárias.
import numpy as np
import pandas as pd
import graphviz
from scipy import stats
from collections import Counter
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn import tree
from sklearn.ensemble import RandomForestClassifier


# ---
# **Motivação** : o debate à volta do desempenho individual dos países em relação aos seus processos de imunização contra a COVID-19 preenche a agenda dos meios de comunicação, os debates mais ou menos corteses nas redes sociais e a preocupação ansiosa de todos pelo "fim disto tudo". Frequentemente, e sobretudo por conta deste último fator, a avaliação relativa dos processos se dá mais subsidiada por achismos, e menos por dados. Queremos exercitar aqui a contratendência popular que, de fato, é o caminho pragmático da avaliação dos dados - em nosso caso, com o apoio de alguma técnica de Aprendizado de Máquinas.
# 
# ---
# **Hipótese** : o número de pessoas vacinadas por dia, por milhão de habitantes, pode ser correlacionado a um número de atributos de ordem socioeconômica.
# 
# ---
# **Procedimento** : 
# * De posse dos conjuntos de dados a serem utilizados no experimento, devemos carregá-los e transformá-los, para posteriormente agregá-los. A chave usada para ligar os conjuntos de dados será o código ISO3166 de cada país, para conveniência. Este dado foi manualmente agregado ao conjunto de dados socioeconômicos original, durante fase preliminar de organização dos dados.
# * Em seguida, sintetizaremos ou selecionaremos variáveis-objetivo que nos sirvam de rótulos às observações eventualmente disponíveis em um conjunto de dados gerado a partir de agregações aplicadas ao conjunto de dados com informações sobre os processos de imunização.
# * Depois disso, exploraremos o conjunto resultante usando técnicas de Árvores de Decisão, por serem explicáveis e de simples treinamento. Assim, enquanto procuramos gerar um modelo preditivo, queremos também verificar que explicações podem eventualmente ser elicitadas por ele acerca da influência dos atributos aqui usado nas variáveis-objetivo.
# 
# ---

# In[2]:


# Alguns parâmetros...
random_state = 19  # semente do gerador de números aleatórios
min_max_depth = 2  # profundidade mínima para as árvores de decisão (se não exaustivas)
max_max_depth = 10  # profundidade máxima para as árvores de decisão 
fracao_corte_design = 0.70 # fração do conjunto de dados a ser considerado no particionamento para Design+Teste ou Treinamento+Validação


# In[3]:


# carga dos conjuntos de dados
dfVacinacao = pd.read_csv('./datasets/COUNTRY_VACCINATIONS.csv', sep=',')  # dados sobre Vacinação
print(f'Dados sobre Vacinação. \n\nPrimeiro(s) registro(s) em {min(dfVacinacao.date)}, em {dfVacinacao.country[dfVacinacao.date == min(dfVacinacao.date)].unique()}. \n\nÚltimo(s) registro(s) em {max(dfVacinacao.date)}, em {dfVacinacao.country[dfVacinacao.date == max(dfVacinacao.date)].unique()}.\n\n')
display(dfVacinacao.describe(include='all'))


# In[4]:


dfSocioEcon = pd.read_csv('./datasets/country_profile_variables_ISOcodes.csv', sep=',')  # dados socioeconômicos
display(dfSocioEcon.describe(include='all'))


# In[5]:


# construindo um conjunto de apoio, com base nas datas de início e pausa das campanhas de cada país
dfISOsVacinacao = pd.DataFrame()

# o código ISO 3166 de cada país
dfISOsVacinacao['iso_code'] = dfVacinacao['iso_code'].unique()

# agregando os atributos socioeconômicos ao conjunto de apoio
dfISOsVacinacao = dfISOsVacinacao.join(dfSocioEcon.set_index('iso_code'), how='inner', on='iso_code', lsuffix='_left')

# os fornecedores contratados e em uso, em cada país
dfISOsVacinacao['fornecedores'] = [dfVacinacao[dfVacinacao.iso_code == cod].vaccines.unique() for cod in dfISOsVacinacao.iso_code]

# a data de abertura da campanha de vacinação, em cada país
dfISOsVacinacao['inicio_vacinacao'] = [dfVacinacao[dfVacinacao.iso_code == cod].date.min() for cod in dfISOsVacinacao.iso_code]

# a média trimada a 10% do número de vacinações diárias por milhão de habitantes, no país
dfISOsVacinacao['daily_vaccinations_per_million'] = [stats.trim_mean(dfVacinacao[dfVacinacao.iso_code == cod].daily_vaccinations_per_million, proportiontocut=0.1) for cod in dfISOsVacinacao.iso_code]

# um atributo categórico arbitrário de referência, para que se possa experimentar uma árvore de decisão: 
# (1) se a média diária de vacinações no país for superior a 1% da população, ou (0) se contrário.
dfISOsVacinacao['vacinacoesDiariasAcimaUmPorCentoPopulacao'] = (dfISOsVacinacao.daily_vaccinations_per_million / 10**4 >= 1.0).astype(int)
print(f"vacinacoesDiariasAcimaUmPorCentoPopulacao: \t{Counter(dfISOsVacinacao['vacinacoesDiariasAcimaUmPorCentoPopulacao'])}")

# outro atributo categórico arbitrário de referência, para que se possa experimentar uma árvore de decisão: 
# (1) se a média diária de vacinações no país for superior à média de todos os países, ou (0) se contrário.
dfISOsVacinacao['vacinacoesDiariasAcimaMedia'] = (dfISOsVacinacao.daily_vaccinations_per_million >= stats.trim_mean(dfISOsVacinacao.daily_vaccinations_per_million, proportiontocut=0.1)).astype(int)
print(f"vacinacoesDiariasAcimaMedia: \t\t\t{Counter(dfISOsVacinacao['vacinacoesDiariasAcimaMedia'])}")

print(f'Dados ajuntados e resumidos. O conjunto resultante tem ', dfISOsVacinacao.shape[0], 'observações, dos ', len(dfVacinacao['iso_code'].unique()), 'países.')


# ---
# Apesar do evidente desbalanço entre o número de classes, seguiremos trabalhando com a variável-objetivo "Vacinações Diárias acima de Um por Cento da População", como mero experimento. Já sobre "Vacinações Diárias Acima da Média", parece mais promissor. Tentaremos algum balanço entre as classes.
# 
# ---
# 

# In[6]:


# checando...
# display(dfISOsVacinacao[dfISOsVacinacao.iso_code == 'BRA'])
# display(dfISOsVacinacao[dfISOsVacinacao.vacinacoesDiariasAcimaUmPorCentoPopulacao == 1])
# display(dfISOsVacinacao[dfISOsVacinacao.vacinacoesDiariasAcimaMedia == 1])
# display(dfISOsVacinacao.describe(include='all'))
display(dfISOsVacinacao.head())


# ---
# Construindo um modelo...
# 
# ---

# In[7]:


# Eliminando atributos que não nos servirão, e criando variáveis-objetivo para dois testes...
X_dfISOsVacinacao = dfISOsVacinacao.copy()
X_colunasExcluir = ['iso_code', 'country', 'Region', 'fornecedores', 'inicio_vacinacao', 'daily_vaccinations_per_million', 'vacinacoesDiariasAcimaUmPorCentoPopulacao', 'vacinacoesDiariasAcimaMedia']
X_dfISOsVacinacao = X_dfISOsVacinacao.drop(columns=X_colunasExcluir)

y_sobreUmPorCento = dfISOsVacinacao.vacinacoesDiariasAcimaUmPorCentoPopulacao.values
y_sobreMedias = dfISOsVacinacao.vacinacoesDiariasAcimaMedia.values


# In[8]:


# Dividindo (grosseiramente) o conjunto de dados em Design e Teste...
X_dfISOsVacinacao_teste =  X_dfISOsVacinacao[int(X_dfISOsVacinacao.shape[0]*fracao_corte_design):]
X_dfISOsVacinacao_design = X_dfISOsVacinacao[:int(X_dfISOsVacinacao.shape[0]*fracao_corte_design)]

y_sobreUmPorCento_teste =  y_sobreUmPorCento[int(y_sobreUmPorCento.shape[0]*fracao_corte_design):]
y_sobreUmPorCento_design = y_sobreUmPorCento[:int(y_sobreUmPorCento.shape[0]*fracao_corte_design)]

y_sobreMedias_teste =  y_sobreMedias[int(y_sobreMedias.shape[0]*fracao_corte_design):]
y_sobreMedias_design = y_sobreMedias[:int(y_sobreMedias.shape[0]*fracao_corte_design)]


# In[9]:


# Dividindo o conjunto de Design em Treinamento e Validação...
# Obs: a rigor, nesta aplicação, usar apenas o corte "Treinamento = Design" seria provavelmente satisfatório.
X_dfISOsVacinacao_treinamento_umPorCento, X_dfISOsVacinacao_validacao_umPorCento, y_treinamento_sobreUmPorCento, y_validacao_sobreUmPorCento = train_test_split(X_dfISOsVacinacao_design, y_sobreUmPorCento_design, test_size=1-fracao_corte_design, random_state=random_state)
X_dfISOsVacinacao_treinamento_Medias,     X_dfISOsVacinacao_validacao_Medias,     y_treinamento_sobreMedias,     y_validacao_sobreMedias     = train_test_split(X_dfISOsVacinacao_design, y_sobreMedias_design, test_size=1-fracao_corte_design, random_state=random_state)


# In[10]:


# Definindo e ajustando um modelo para a avaliação "sobreUmPorCento"
melhorScore_sobreUmPorCento = (0, 0.0)

for m in range(min_max_depth, max_max_depth+1):
    clf_sobreUmPorCento = tree.DecisionTreeClassifier(random_state=random_state, class_weight='balanced', max_depth=m)
    
    # Ajustando o modelo de Predição para a variável-objetivo "y_paraUmPorCento"
    clf_sobreUmPorCento_ajustado = clf_sobreUmPorCento.fit(X_dfISOsVacinacao_treinamento_umPorCento, y_treinamento_sobreUmPorCento)
    
    # Avaliando...
    score_validacao_sobreUmPorCento = clf_sobreUmPorCento_ajustado.score(X_dfISOsVacinacao_validacao_umPorCento, y_validacao_sobreUmPorCento)
    if score_validacao_sobreUmPorCento > melhorScore_sobreUmPorCento[1]:
        melhorScore_sobreUmPorCento = (m, score_validacao_sobreUmPorCento)
        
print(melhorScore_sobreUmPorCento)


# In[11]:


# Definindo e ajustando um modelo para a avaliação "sobreMedias"
melhorScore_sobreMedias = (0, 0.0)

for m in range(min_max_depth, max_max_depth+1):
    clf_sobreMedias = tree.DecisionTreeClassifier(random_state=random_state, class_weight='balanced', max_depth=m)
    
    # Ajustando o modelo de Predição para a variável-objetivo "y_sobreMedias"
    clf_sobreMedias_ajustado = clf_sobreMedias.fit(X_dfISOsVacinacao_treinamento_Medias, y_treinamento_sobreMedias)
    
    # Avaliando...
    score_validacao_sobreMedias = clf_sobreMedias_ajustado.score(X_dfISOsVacinacao_validacao_Medias, y_validacao_sobreMedias)
    if score_validacao_sobreMedias > melhorScore_sobreMedias[1]:
        melhorScore_sobreMedias = (m, score_validacao_sobreMedias)
    
print(melhorScore_sobreMedias)


# In[12]:


# Definindo dois classificadores calcados em Árvores de Decisão Binária, ajustando a profundidade com base no processo de validação
clf_sobreUmPorCento = tree.DecisionTreeClassifier(random_state=random_state, class_weight='balanced', max_depth=melhorScore_sobreUmPorCento[0])
clf_sobreMedias     = tree.DecisionTreeClassifier(random_state=random_state, class_weight='balanced', max_depth=melhorScore_sobreMedias[0])


# In[13]:


# Testando esses classificadores...
# TODO: aqui, retreino o modelo. Melhorar!
clf_sobreUmPorCento_ajustado = clf_sobreUmPorCento.fit(X_dfISOsVacinacao_treinamento_umPorCento, y_treinamento_sobreUmPorCento)
clf_sobreMedias_ajustado = clf_sobreMedias.fit(X_dfISOsVacinacao_treinamento_Medias, y_treinamento_sobreMedias)


# In[14]:


# validando os modelos treinados...
score_teste_sobreUmPorCento = clf_sobreUmPorCento_ajustado.score(X_dfISOsVacinacao_teste, y_sobreUmPorCento_teste)
score_teste_sobreMedias = clf_sobreMedias_ajustado.score(X_dfISOsVacinacao_teste, y_sobreMedias_teste)

print(f'Score para "sobreUmPorCento" (teste): \t{score_teste_sobreUmPorCento}')
print(f'Score para "sobreMedias" (teste): \t{score_teste_sobreMedias}')


# In[15]:


# Expondo a árvore de decisão associada à abordagem "sobreUmPorCento"
graphviz_dados = tree.export_graphviz(clf_sobreUmPorCento_ajustado, out_file=None, 
                                      feature_names=X_dfISOsVacinacao_teste.columns, class_names = ['fracassa', 'consegue'],
                                      filled=True, rounded=True, special_characters=True)
graphviz_grafico = graphviz.Source(graphviz_dados) 
graphviz_grafico.render("VacinacaoAcimaUmPorCento_ArvoreDecisao.dot")

get_ipython().system(' dot -Tpng VacinacaoAcimaUmPorCento_ArvoreDecisao.dot -o VacinacaoAcimaUmPorCento_ArvoreDecisao.png')


# In[16]:


# Expondo a árvore de decisão associada à abordagem "sobreMedias"
graphviz_dados = tree.export_graphviz(clf_sobreMedias_ajustado, out_file=None, 
                                      feature_names=X_dfISOsVacinacao_teste.columns, class_names = ['fracassa', 'consegue'],
                                      filled=True, rounded=True, special_characters=True)
graphviz_grafico = graphviz.Source(graphviz_dados) 
graphviz_grafico.render("VacinacaoAcimaMedia_ArvoreDecisao.dot") 

get_ipython().system(' dot -Tpng VacinacaoAcimaMedia_ArvoreDecisao.dot -o VacinacaoAcimaMedia_ArvoreDecisao.png')


# ---
# Tentaremos validação cruzada, visando observar se conseguiríamos um resultado melhor; o conjunto de dados não é muito grande e, na separação dos conjuntos de Design e Teste, talvez tenhamos ficado com poucos casos para o treinamento. Vamos tentar estimar a diferença mediante validação cruzada.
# 
# ---

# In[17]:


# Definindo dois classificadores calcados em Árvores de Decisão Binária, ajustando a profundidade com base no processo de validação
clf_sobreUmPorCento = tree.DecisionTreeClassifier(random_state=random_state, class_weight='balanced')
clf_sobreMedias     = tree.DecisionTreeClassifier(random_state=random_state, class_weight='balanced')

clf_sobreUmPorCento_crossValScores = cross_val_score(clf_sobreUmPorCento, X_dfISOsVacinacao, y_sobreUmPorCento) 
clf_sobreMedias_crossValScores = cross_val_score(clf_sobreMedias, X_dfISOsVacinacao, y_sobreMedias) 

# Haveria melhoria?
print(f'Diferenca para sobreUmPorCento: \t{abs(clf_sobreUmPorCento_crossValScores.mean()-score_teste_sobreUmPorCento)}')
print(f'Diferenca para sobreMedias: \t\t{abs(clf_sobreMedias_crossValScores.mean()-score_teste_sobreMedias)}')


# ---
# Finalmente, um teste com Random Forests...
# 
# ---

# In[18]:


clf_sobreUmPorCento_randomForest = RandomForestClassifier(random_state=random_state, max_depth=max_max_depth, class_weight='balanced')
clf_sobreMedias_randomForest     = RandomForestClassifier(random_state=random_state, max_depth=max_max_depth, class_weight='balanced')

clf_sobreUmPorCento_randomForest_ajustado = clf_sobreUmPorCento_randomForest.fit(X_dfISOsVacinacao_treinamento_umPorCento, y_treinamento_sobreUmPorCento)
clf_sobreMedias_randomForest_ajustado     = clf_sobreMedias_randomForest.fit(X_dfISOsVacinacao_treinamento_Medias, y_treinamento_sobreMedias)


# In[19]:


score_teste_sobreUmPorCento = clf_sobreUmPorCento_randomForest_ajustado.score(X_dfISOsVacinacao_teste, y_sobreUmPorCento_teste)
score_teste_sobreMedias = clf_sobreMedias_randomForest_ajustado.score(X_dfISOsVacinacao_teste, y_sobreMedias_teste)

print(f'Score para "sobreUmPorCento" (teste): \t{score_teste_sobreUmPorCento}')
print(f'Score para "sobreMedias" (teste): \t{score_teste_sobreMedias}')


# In[20]:


# Plota cinco estimadores para 'sobreUmPorCento'
for i in range(5):
    graphviz_dados = tree.export_graphviz(clf_sobreUmPorCento_randomForest.estimators_[i], out_file=None, 
                                          feature_names=X_dfISOsVacinacao.columns, class_names = ['fracassa', 'consegue'],
                                          filled=True, rounded=True, special_characters=True)
    graphviz_grafico = graphviz.Source(graphviz_dados) 
    graphviz_grafico.render(f"VacinacaoAcimaUmPorCento_RandomForest_estimador{i}.dot")

    get_ipython().system(' dot -Tpng VacinacaoAcimaUmPorCento_RandomForest_estimador{i}.dot -o VacinacaoAcimaUmPorCento_RandomForest_estimador{i}.png')


# In[21]:


# Plota cinco estimadores para 'sobreMedias'
for i in range(5):
    graphviz_dados = tree.export_graphviz(clf_sobreMedias_randomForest.estimators_[i], out_file=None, 
                                          feature_names=X_dfISOsVacinacao.columns, class_names = ['fracassa', 'consegue'],
                                          filled=True, rounded=True, special_characters=True)
    graphviz_grafico = graphviz.Source(graphviz_dados) 
    graphviz_grafico.render(f"VacinacaoAcimaMedia_RandomForest_estimador{i}.dot") 

    get_ipython().system(' dot -Tpng VacinacaoAcimaMedia_RandomForest_estimador{i}.dot -o VacinacaoAcimaMedia_RandomForest_estimador{i}.png')


# <font color='yellow'>RASCUNHO</font>

# In[22]:


# Jupyter, pare!
assert False


# ---
# *Um primeiro exame, lançando mão de uma árvore de decisão - pura curiosidade...*
# 
# ---

# In[ ]:


X_dfISOsVacinacao = dfISOsVacinacao.copy()
X_colunasExcluir = ['iso_code', 'country', 'Region', 'fornecedores', 'inicio_vacinacao', 'daily_vaccinations_per_million', 'vacinacoesDiariasAcimaUmPorCentoPopulacao', 'vacinacoesDiariasAcimaMedia']
X_dfISOsVacinacao = X_dfISOsVacinacao.drop(columns=X_colunasExcluir)

y_sobreUmPorCento = dfISOsVacinacao.vacinacoesDiariasAcimaUmPorCentoPopulacao.values
y_sobreMedias = dfISOsVacinacao.vacinacoesDiariasAcimaMedia.values

clf1 = tree.DecisionTreeClassifier(random_state=random_state, max_depth=3)
clf2 = tree.DecisionTreeClassifier(random_state=random_state, max_depth=3)
clf_sobreUmPorCento = clf1.fit(X_dfISOsVacinacao, y_sobreUmPorCento)
clf_sobreMedias = clf2.fit(X_dfISOsVacinacao, y_sobreMedias)


# In[ ]:


graphviz_dados = tree.export_graphviz(clf_sobreUmPorCento, out_file=None, 
                                      feature_names=X_dfISOsVacinacao.columns, class_names = ['fracassa', 'consegue'],
                                      filled=True, rounded=True, special_characters=True)
graphviz_grafico = graphviz.Source(graphviz_dados) 
graphviz_grafico.render("VacinacaoAcimaUmPorCento_preliminar.dot")

get_ipython().system(' dot -Tpng VacinacaoAcimaUmPorCento_preliminar.dot -o VacinacaoAcimaUmPorCento_preliminar.png')


# In[ ]:


graphviz_dados = tree.export_graphviz(clf_sobreMedias, out_file=None, 
                                      feature_names=X_dfISOsVacinacao.columns, class_names = ['fracassa', 'consegue'],
                                      filled=True, rounded=True, special_characters=True)
graphviz_grafico = graphviz.Source(graphviz_dados) 
graphviz_grafico.render("VacinacaoAcimaMedia_preliminar.dot") 

get_ipython().system(' dot -Tpng VacinacaoAcimaMedia_preliminar.dot -o VacinacaoAcimaMedia_preliminar.png')


# In[ ]:




