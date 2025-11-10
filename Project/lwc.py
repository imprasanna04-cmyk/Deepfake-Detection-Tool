import torch 

v = torch.tensor([[-1,4], [2,5]])
y = torch.tensor([3,3,55,4,2,6], dtype=float)

print(v)
print(y)

print(f"Reshaping the tensor with desired matrix form : {y.reshape(3,-1)}")

print(y)

print(v.shape) #structure i.e dimensionality
print(v.size()) 
print(v.numel()) #length 


# creating zero tensor. Why ? 
z = torch.tensor([], dtype=float)
print(z.new_zeros(2,3))

#creating ones tensor. Why ? to create identity matrix
o = torch.tensor([], dtype=int)
sq = torch.tensor([[1,4,0],[2,5,6], [4,2,8]])
print(sq)


#create a tensor with random values 
r = torch.randn(1)
print(r)


expo = torch.exp(r)
print(expo)

# Accessing the elements of a tensor 
tensor1 = torch.arange(1,9, dtype=int)
rs_tensor1 = torch.reshape(tensor1, [4,2])
print(f"Creating desired tensor : {tensor1}")
print(f"Reshaping the tensor into dimensions(mXn): {rs_tensor1}")
print(f"Accessing the tensor elements just like arrays: {rs_tensor1[1:2]}")
