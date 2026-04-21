
def w_sum(a,b):
    output=0
    for i in range(len(a)):
        output+=a[i]*b[i]
    return output
def vec_mat_mul(vec,matrix):
    output=[0,0,0]
    for i in range(len(vec)):
        output[i]=w_sum(vec,matrix[i])
    return output
def neural_network(inp,weight):
    pred=vec_mat_mul(inp,weight)
    return pred
weights=[[0.2,0.13,0,3],[0,2,0.1],[0.9,0.65,0.43]]
inp=[0.65,0.8,0.9]
print(neural_network(inp,weights))
