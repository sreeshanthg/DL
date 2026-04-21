a ,b=map(int,input("enter numbers: ").split());
print("Sum is:",a+b);



n=int(input("enter number: "));
if n==1:
    print("neither prime nor composite");
elif n<1:
    print("enter positive number");
else:
   for i in range(2,n):
        if n%i==0:
            print("composite");
            break;
        else:
            print("prime");

s=input("Enter string: ")
if s==s[::-1]:
    print("palindrome");
else:
    print("not palindrome");


n=int(input("enter number: "));
fact=1;
for i in range(2,n+1):
    fact=fact*i;
print("factorial:",fact)
