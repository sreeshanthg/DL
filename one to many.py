def neural_network(input,weight):
    pred=ele_mul(input,weight)
    return pred
def ele_mul(number,vector):
    output=[0,0,0]
    for i in range(len(vector)):
        output[i]=number*vector[i]
    return output
weights=[0.3,0.2,0.9]
inp_rec=[0.65,0.8,0.9]
inp=inp_rec[0];
print(neural_network(inp,weights))
