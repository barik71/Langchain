from pydantic import BaseModel,EmailStr,Field
from typing import Optional

class Student(BaseModel):
    name: str ='mahfuz' # default value 
    age: Optional[int] = None  # optional field
    email: Optional[EmailStr] = None  # optional field with email validation
    cgpa: float = Field(gt=0, le = 4.0, description="CGPA must be between 0 and 4.0")  # field with constraints

new_student = {'age':35, 'email':'abc@gmail.com','cgpa':3.55}  # missing 'name' field, will use default value
student = Student(**new_student)

print(student.name)  # will print 'mahfuz' as default value
print(student)

# convert to dictionary
student_dict = dict(student)

# convert to JSON
student_json = student.model_dump_json()  # convert to JSON
print(student_json)