w=[0.1,0.2,0]
a=[8.5,9.5,9]
b=[0.2,0.3,1.5]
c=[0.65,1.2,1.3]
inp=[a[0],b[0],c[0]]
def neural_network(input,weight):
    pred=weighted_sum(input,weight)
    return pred
def weighted_sum(a,b):
    output=0
    for i in range(len(a)):
        output+=(a[i]*b[i])
    return output
print(neural_network(inp,w))
