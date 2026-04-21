weight=0.1
input=[8.5,9.5,10,9]
def neural_network(input,weight):
    pred=input*weight
    return pred
inp=input[0]
pred=neural_network(inp,weight)
print(pred)
